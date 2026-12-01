"""Bounded trajectory scores. Unknown evidence invalidates data, not its reward."""
from dataclasses import dataclass
import hashlib
import json
import math

from .contracts import ContractError


def stage_plan_digest(plan):
    # Producer canonical JSON preserves Unicode; do not change legacy consumer hashes.
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class RewardConfig:
    version: str = "navigation_pqc_v1"
    goal_radius: float = 25.0      # dataset units
    time_cost: float = 0.005
    recovery_weight: float = 0.0
    recovery_window: int = 16
    recovery_min_progress: float = 1.0
    trajectory_mse_weight: float = 0.0
    trajectory_mse_scale: float = 25.0

    def __post_init__(self):
        if self.version not in {"navigation_pqc_v1", "navigation_stages_v2", "navigation_stages_v3"}:
            raise ValueError("Unsupported reward version")
        if (not all(math.isfinite(v) for v in (self.goal_radius, self.time_cost, self.recovery_weight,
                                              self.recovery_min_progress))
                or self.goal_radius <= 0 or self.time_cost != .005
                or self.recovery_weight not in (0, .5) or self.recovery_window < 3
                or self.recovery_min_progress < 0):
            raise ValueError("Unsupported reward configuration; version changes require calibration")
        if (not math.isfinite(self.trajectory_mse_weight) or self.trajectory_mse_weight < 0
                or not math.isfinite(self.trajectory_mse_scale) or self.trajectory_mse_scale <= 0):
            raise ValueError("Trajectory MSE requires nonnegative weight and positive scale")


def trajectory_mse(positions, reference_positions, episode_steps):
    """Mean xyz squared error in dataset units, aligned by original episode step.

    Reference index zero is the original start; steps past the GT hold its endpoint.
    Missing/invalid GT is an error, never silently a perfect match.
    """
    def checked(rows):
        if not rows or any(len(row) != 3 or any(
                not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x)
                for x in row) for row in rows):
            raise ContractError("Trajectory MSE requires nonempty finite xyz positions")
    checked(positions)
    checked(reference_positions)
    if len(positions) != len(episode_steps) or any(type(i) is not int or i < 1 for i in episode_steps):
        raise ContractError("Trajectory MSE requires aligned positive episode steps")
    if any(b != a + 1 for a, b in zip(episode_steps, episode_steps[1:])):
        raise ContractError("Trajectory MSE episode steps must be contiguous")
    error = sum(sum((x - y) ** 2 for x, y in zip(position, reference_positions[
        min(step, len(reference_positions) - 1)])) / 3
        for position, step in zip(positions, episode_steps)) / len(positions)
    if not math.isfinite(error):
        raise ContractError("Nonfinite trajectory MSE")
    return error


@dataclass(frozen=True)
class Evidence:
    distance: float
    goal_distance: float
    collision: bool
    required_complete: bool
    angle_error: float | None
    alignment_allowed: bool
    perturbation_id: str | None = None
    stage_plan_sha256: str | None = None
    stage_index: int | None = None
    stage_count: int | None = None
    progress_potential: float | None = None
    stop_ready: bool | None = None


def evidence(privileged, scale=1.0, *, pose=None, camera=None, specification=None, perturbation_id=None):
    if "endpoint_xy" in privileged["distance_components"]:
        return producer_evidence(privileged, scale, pose=pose, camera=camera,
                                 specification=specification, perturbation_id=perturbation_id)
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("Invalid reward coordinate scale")
    validity = privileged["per_field_validity"]
    for key in ("collision", "distance_components", "stage_evidence"):
        if validity.get(key) is not True:
            raise ContractError(f"Reward evidence unavailable: {key}")
        if not privileged["per_field_source"].get(key):
            raise ContractError(f"Reward evidence source missing: {key}")
    collision = privileged["collision_ever"]
    if type(collision) is not bool or type(privileged["collision_this_step"]) is not bool:
        raise ContractError("Unknown collision cannot be treated as free space")
    distances, stage = privileged["distance_components"], privileged["stage_evidence"]
    values = [distances["task_remaining"] / scale, distances["goal_region"] / scale]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ContractError("Invalid route/goal distance")
    if any(type(stage.get(key)) is not bool for key in ("required_complete", "alignment_allowed")):
        raise ContractError("Unknown task stage")
    angle = None
    if stage["alignment_allowed"]:
        if validity.get("target_geometry") is not True or not privileged["target_geometry"]:
            raise ContractError("Alignment requested without verified target geometry")
        geom = privileged["target_geometry"]
        angle = geom["bearing"] - geom["camera_heading"]
        if not math.isfinite(angle):
            raise ContractError("Invalid target angle")
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
    return Evidence(*values, collision, stage["required_complete"], angle,
                    stage["alignment_allowed"], stage.get("external_perturbation_id"))


def producer_evidence(p, scale, *, pose, camera, specification, perturbation_id):
    """Interpret observed producer geometry using an audited task reward spec.

    No stage label is inferred from a caption, proximity, or a list of targets.
    Single-goal tasks must be explicitly declared in the consumer manifest.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("Invalid reward coordinate scale")
    validity, sources = p["per_field_validity"], p["per_field_source"]
    for key in ("collision_this_step", "collision_ever", "target_geometry"):
        if validity.get(key) is not True or not sources.get(key) or p[key] is None:
            raise ContractError(f"Producer reward evidence unavailable: {key}")
    if type(p['collision_ever']) is not bool or type(p['collision_this_step']) is not bool:
        raise ContractError("Unknown collision cannot be treated as free space")
    spec = specification or {}
    stage = p.get('stage_evidence')
    single = spec.get('mode') == 'single_goal'
    if single:
        if p.get('ordered_targets') and len(p['ordered_targets']) > 1:
            raise ContractError('single_goal declaration conflicts with ordered targets')
        complete = True  # No required intermediate stages, explicitly declared by the manifest.
        alignment = spec.get('alignment_allowed', False)
    else:
        if (not isinstance(stage, dict) or validity.get('stage_evidence') is not True
                or not sources.get('stage_evidence') or type(stage.get('required_complete')) is not bool
                or type(stage.get('alignment_allowed')) is not bool):
            raise ContractError('Stage evidence unavailable; provide audited single_goal reward_spec or observed stages')
        complete, alignment = stage['required_complete'], stage['alignment_allowed']
    if type(alignment) is not bool:
        raise ContractError('alignment_allowed must be boolean')
    key = spec.get('goal_distance', 'endpoint_xy')
    if key not in {'endpoint_xy', 'target_building_xy', 'target_surface'}:
        raise ContractError('Unknown producer goal distance definition')
    marker = 'distance_components.' + key
    value = p['distance_components'][key]
    if validity.get(marker) is not True or not sources.get(marker) or value is None or not math.isfinite(value) or value < 0:
        raise ContractError('Goal distance evidence unavailable')
    goal = value / scale
    if single:
        remaining = goal
    else:
        # Multi-stage progress must be supplied by observed stage evidence;
        # endpoint distance alone is not a route-to-all-required-targets metric.
        remaining = stage.get('task_remaining')
        if remaining is None or not math.isfinite(remaining) or remaining < 0:
            raise ContractError('Multi-stage task_remaining evidence unavailable')
        remaining /= scale
    angle = None
    if alignment:
        if pose is None or camera is None or len(pose) != 4 or not all(math.isfinite(x) for x in pose):
            raise ContractError('Alignment needs an observed world pose (or audited original start pose)')
        target = p['target_geometry']['position']
        offset = camera.get('position', [0., 0., 0.])
        yaw = pose[3]
        cx = pose[0] + math.cos(yaw)*offset[0] - math.sin(yaw)*offset[1]
        cy = pose[1] + math.sin(yaw)*offset[0] + math.cos(yaw)*offset[1]
        angle = math.atan2(target[1]-cy, target[0]-cx) - yaw - camera.get('yaw', 0.)
        angle = (angle + math.pi) % (2*math.pi) - math.pi
    extra = {}
    if spec.get('mode') == 'ordered_landmarks':
        plan = spec.get('stage_plan', {})
        if (plan.get('version') != 'ordered_landmarks_v1' or not plan.get('stages')
                or plan.get('sha256') != stage_plan_digest({k: v for k, v in plan.items() if k != 'sha256'})
                or stage.get('version') != plan['version'] or stage.get('plan_sha256') != plan['sha256']
                or sources['stage_evidence'] not in (
                    'observed_pose_ordered_stages:' + plan['sha256'],
                    'native_pose_with_dataset_prefix_stages:' + plan['sha256'])):
            raise ContractError('Stage plan version/hash/source mismatch')
        index, count, potential = stage.get('stage_index'), stage.get('stage_count'), stage.get('progress_potential')
        if (type(index) is not int or type(count) is not int or count != len(plan['stages'])
                or not 0 <= index <= count or type(stage.get('stop_ready')) is not bool
                or complete != (index == count) or not isinstance(potential, (int, float))
                or not math.isfinite(potential) or not index <= potential <= index + .8
                or (complete and potential != count)):
            raise ContractError('Invalid ordered stage state')
        expected = plan['stages'][min(index, count-1)]
        if (p['target_geometry'] != expected['target'] or stage.get('active_target') != expected['target']
                or stage.get('target_index') != expected['target_index']
                or stage.get('stage_type') != ('stop' if complete else expected['kind'])
                or angle is None or not isinstance(stage.get('heading_error'), (int, float))
                or not math.isfinite(stage['heading_error'])
                or abs((stage['heading_error']-angle+math.pi) % (2*math.pi)-math.pi) > 1e-5):
            raise ContractError('Active stage geometry/heading mismatch')
        ready = complete and goal < expected['radius']/scale and abs(angle) <= plan['angle_tolerance']
        if stage['stop_ready'] != ready:
            raise ContractError('Stop readiness conflicts with observed pose/stages')
        extra = dict(stage_plan_sha256=plan['sha256'], stage_index=index, stage_count=count,
                     progress_potential=float(potential), stop_ready=ready)
    return Evidence(remaining, goal, p['collision_ever'], complete, angle, alignment, perturbation_id, **extra)


def alignment_quality(error):
    error = (error + math.pi) % (2 * math.pi) - math.pi
    deadband = math.radians(5)
    u = max(abs(error) - deadband, 0) / (math.pi - deadband)
    return (1 + math.cos(math.pi * u)) / 2


STAGED_VERSIONS = ('navigation_stages_v2', 'navigation_stages_v3')


def score_trajectory(initial, steps, terminal_reason, *, profile, config=RewardConfig(), focus=None, turn_stage=None,
                     positions=None, reference_positions=None, episode_steps=None):
    """navigation_stages_v3 = v2 for focus 'stop'. Focus 'turn' (the group only has to
    complete its target turn stage `turn_stage`): outcome -5 collision, -5 invalid/early
    stop, 0 timeout or valid stop; progress = potential gain / (turn_stage+1 - initial
    potential, at least 1), clipped to [-1, 1], so completing the target turn is +1."""
    if config.version == 'navigation_stages_v3' and focus not in ('turn', 'stop'):
        raise ContractError('navigation_stages_v3 requires the anchor focus (turn or stop)')
    if not steps or len(steps) > 200:
        raise ContractError("Score requires a complete nonempty trajectory of at most 200 steps")
    final = steps[-1]
    collided = initial.collision or any(step.collision for step in steps)
    if collided and terminal_reason != "collision":
        raise ContractError("Collision must terminate the training task")
    if terminal_reason == "collision" and not collided:
        raise ContractError("Collision terminal without evidence")
    valid_stop = (terminal_reason == "stop" and not collided
                  and final.goal_distance < config.goal_radius and final.required_complete
                  and final.stop_ready is not False)
    if collided:
        outcome = -5.0
    elif terminal_reason == "stop":
        outcome = 10.0 if valid_stop else -5.0
    elif terminal_reason == "task_timeout":
        outcome = -5.0
    elif terminal_reason == "probe_end" and profile == "fixed_probe":
        outcome = 0.0
    else:
        raise ContractError("Incomplete or inconsistent trajectory terminal")
    progress = max(-1.0, min(1.0, (initial.distance - final.distance)
                            / max(initial.distance, config.goal_radius)))
    qualities = [alignment_quality(s.angle_error) if s.alignment_allowed else 0.0 for s in steps]
    if config.version in STAGED_VERSIONS:
        observations = [initial, *steps]
        if (initial.stage_plan_sha256 is None
                or any(s.stage_plan_sha256 != initial.stage_plan_sha256 or s.stage_count != initial.stage_count
                       or s.progress_potential is None or s.stage_index is None for s in observations)
                or any(not a.stage_index <= b.stage_index <= a.stage_index+1
                       for a, b in zip(observations, observations[1:]))):
            raise ContractError('Staged reward requires consistent ordered observed stages')
        # Telescoping potential gives pure turns signal without distance gates.
        # A turn-away/turn-back cycle cannot collect repeated progress rewards.
        progress = max(-1., min(1., (final.progress_potential-initial.progress_potential)
                               / max(1, initial.stage_count-initial.stage_index)))
        if focus == 'turn':
            if turn_stage is None:
                raise ContractError('turn focus requires its target turn stage')
            progress = max(-1., min(1., (final.progress_potential-initial.progress_potential)
                                   / max(1., turn_stage+1-initial.progress_potential)))
            outcome = -5. if collided else -5. if terminal_reason == 'stop' and not valid_stop else 0.
        quality = sum(qualities)/len(qualities)
        if collided or (terminal_reason == 'stop' and not valid_stop):
            quality = 0.
    elif initial.stage_plan_sha256 is not None:
        raise ContractError('Ordered stages require a navigation_stages reward')
    elif profile == "fixed_probe" or initial.goal_distance < config.goal_radius:
        quality = sum(qualities[-3:]) / min(3, len(qualities))
        if collided or (terminal_reason == "stop" and not valid_stop):
            quality = 0.0
    else:
        gates = [initial.distance * (1 - j / 8) for j in range(1, 9)]
        passed, quality = set(), 0.0
        for step, q in zip(steps, qualities):
            for index, gate in enumerate(gates):
                if index not in passed and step.distance <= gate:
                    passed.add(index)
                    quality += q / 8
    # One explicitly configured external perturbation per probe in v1.
    events = {s.perturbation_id for s in [initial, *steps] if s.perturbation_id is not None}
    if len(events) > 1:
        raise ContractError("v1 reward supports one externally identified perturbation per rollout")
    recovery = 0.0
    if events:
        observations = [initial, *steps]
        event = next(iter(events))
        start = next(i for i, s in enumerate(observations) if s.perturbation_id == event)
        streak = 0
        for i in range(start + 1, min(len(observations), start + config.recovery_window + 1)):
            step = observations[i]
            aligned = (not step.collision and step.alignment_allowed
                       and abs(step.angle_error) <= math.radians(10))
            streak = streak + 1 if aligned else 0
            if streak >= 3 and observations[start].distance - step.distance >= config.recovery_min_progress:
                recovery = max(0, 1 - (i - start) / config.recovery_window)
                break
    if collided or (terminal_reason == "stop" and not valid_stop):
        recovery = 0.0
    parts = {"outcome": outcome, "time": -config.time_cost * len(steps),
             "progress": progress, "alignment": .5 * quality,
             "recovery": config.recovery_weight * recovery}
    mse = None
    if config.trajectory_mse_weight > 0:
        if positions is None or reference_positions is None or episode_steps is None or len(positions) != len(steps):
            raise ContractError("Enabled trajectory MSE requires GT and every executed position")
        mse = trajectory_mse(positions, reference_positions, episode_steps)
        parts['trajectory_mse'] = -config.trajectory_mse_weight * min(
            mse / config.trajectory_mse_scale ** 2, 1.0)
    result = {"total": sum(parts.values()), "parts": parts, "valid_stop": valid_stop,
              "collision": collided, "steps": len(steps)}
    if mse is not None:
        result['trajectory_mse'] = {'mse': mse, 'alignment': 'episode_step',
                                  'scale': config.trajectory_mse_scale, 'weight': config.trajectory_mse_weight}
    if config.version in STAGED_VERSIONS:
        result['stages'] = {'initial_index': initial.stage_index, 'final_index': final.stage_index,
            'stage_count': final.stage_count, 'turns_completed': final.stage_index//2-initial.stage_index//2,
            'stop_ready': final.stop_ready, 'final_heading_error': final.angle_error,
            'early_stop': terminal_reason == 'stop' and not valid_stop,
            'ready_but_timeout': terminal_reason == 'task_timeout' and final.stop_ready}
        if config.version == 'navigation_stages_v3':
            result['stages'].update(focus=focus, **turn_heading(initial, steps, turn_stage))
    return result


def turn_heading(initial, steps, turn_stage):
    """Heading quality around the completion of the target turn stage (degrees, absolute)."""
    row = {'turn_stage': turn_stage, 'turn_completion_step': None, 'turn_completion_heading_error_deg': None,
           'heading_error_deg_plus4': None, 'heading_error_deg_plus8': None}
    if turn_stage is None or initial.stage_index > turn_stage:
        return row
    done = next((i for i, s in enumerate(steps) if s.stage_index > turn_stage), None)
    if done is None:
        return row
    degrees = lambda i: (abs(math.degrees(steps[i].angle_error))
                         if i < len(steps) and steps[i].angle_error is not None else None)
    row.update(turn_completion_step=done+1, turn_completion_heading_error_deg=degrees(done),
               heading_error_deg_plus4=degrees(done+4), heading_error_deg_plus8=degrees(done+8))
    return row
