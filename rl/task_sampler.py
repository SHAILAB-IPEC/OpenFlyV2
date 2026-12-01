"""Environment-affine, resumable task sampling and trajectory identity audit."""
import copy
import posixpath
import random
from dataclasses import dataclass

from .contracts import ContractError, REQUIRED_ENVS, digest


def canonical_identity(value, aliases=None):
    value = str(value).replace("\\", "/")
    for source, target in sorted((aliases or {}).items(), key=lambda p: -len(p[0])):
        if value == source or value.startswith(source.rstrip("/") + "/"):
            value = target.rstrip("/") + value[len(source.rstrip("/")):]
            break
    return posixpath.normpath(value)


def audit_manifest(manifest, *, real=False):
    if real and manifest.get("example_only"):
        raise ContractError("Replace the example manifest with audited real task identities")
    records = manifest["tasks"]
    if not records:
        raise ContractError("Empty task manifest")
    aliases = manifest.get("identity_aliases", {})
    held_out = {canonical_identity(v, aliases) for v in manifest.get("official_test_trajectory_ids", [])}
    if real and not held_out:
        raise ContractError("Real training requires canonical official-test exclusions")
    seen_ids, identity_splits = set(), {}
    for record in records:
        required = {"task_id", "env_id", "trajectory_id", "split", "task_manifest_ref", "anchor"}
        if not required <= record.keys() or record["split"] not in {"train", "val", "official_test"}:
            raise ContractError("Task identity/split/anchor metadata missing")
        if record["task_id"] in seen_ids:
            raise ContractError("Duplicate task_id (caption aliases need distinct task IDs)")
        seen_ids.add(record["task_id"])
        identities = {canonical_identity(v, aliases) for v in
                      [record["trajectory_id"], *record.get("trajectory_aliases", [])]}
        if record["split"] == "train" and identities & held_out:
            raise ContractError("Official-test trajectory found in training")
        for key in identities:
            old = identity_splits.setdefault(key, record["split"])
            if old != record["split"]:
                raise ContractError(f"Trajectory leakage across splits: {key}")
    return digest(manifest)


class TaskSampler:
    def __init__(self, manifest, env_ids, seed=0, *, full_8env=False, real=False):
        self.manifest_hash = audit_manifest(manifest, real=real)
        self.env_ids = tuple(env_ids)
        if len(set(env_ids)) != len(env_ids) or not env_ids:
            raise ContractError("Empty or duplicated environment list")
        if full_8env and set(env_ids) != set(REQUIRED_ENVS):
            raise ContractError("full_8env requires exactly the eight agreed environments")
        self.pools = {env: [r for r in manifest["tasks"] if r["env_id"] == env and r["split"] == "train"]
                      for env in env_ids}
        if any(not pool for pool in self.pools.values()):
            raise ContractError("Required environment has no training tasks")
        self.rng = {env: random.Random(int(digest([seed, env])[:16], 16)) for env in env_ids}
        self.queues = {env: [] for env in env_ids}
        self.cursor = 0
        self.focus_schedule = manifest.get('training_focus_schedule', [])
        if any(f not in {'turn', 'stop'} for f in self.focus_schedule):
            raise ContractError('Unknown training focus')
        self.focus_cursors = {env: 0 for env in env_ids}
        self.focus_queues = {env: {} for env in env_ids}

    def sample(self, env_id):
        if env_id not in self.pools:
            raise ContractError("ENV_MISMATCH: unknown task pool")
        focus = None
        if self.focus_schedule:
            available = {a['focus'] for task in self.pools[env_id] for a in task.get('training_anchors', [])}
            schedule = [f for f in self.focus_schedule if f in available]
            if not schedule:
                raise ContractError('Environment has no anchors for the requested focus schedule')
            focus = schedule[self.focus_cursors[env_id] % len(schedule)]
            self.focus_cursors[env_id] += 1
            queue = self.focus_queues[env_id].setdefault(focus, [])
            if not queue:
                queue.extend(i for i, task in enumerate(self.pools[env_id])
                             if any(a['focus'] == focus for a in task.get('training_anchors', [])))
                self.rng[env_id].shuffle(queue)
            task = copy.deepcopy(self.pools[env_id][queue.pop()])
        else:
            task = self._sample_unfocused(env_id)
        anchors = [a for a in task.get('training_anchors', []) if focus is None or a['focus'] == focus]
        if anchors:
            # One choice per GROUP, shared by all G members and persisted in the
            # sampler RNG. Keep one task identity per source trajectory.
            chosen = self.rng[env_id].choice(anchors)
            task['anchor'] = copy.deepcopy(chosen['anchor'])
            task['training_focus'] = chosen['focus']
            if chosen.get('turn_perturbation') and self.rng[env_id].random() < .5:
                import math
                spec = chosen['turn_perturbation']
                error = math.radians(self.rng[env_id].uniform(10, 25))
                kind = self.rng[env_id].choice(('overshoot', 'undershoot'))
                sign = 1 if spec['turn_delta'] > 0 else -1
                yaw = spec['remaining_yaw'] + sign * error * (1 if kind == 'overshoot' else -1)
                count = max(1, math.ceil(abs(yaw) / math.radians(15)))
                actions = [[0., 0., 0., yaw / count, 0.] for _ in range(count)]
                actions += [[spec['forward_step'], 0., 0., 0., 0.] for _ in range(self.rng[env_id].randint(1, 3))]
                task['perturbation_spec'] = {'at':'anchor','seed':self.rng[env_id].randrange(2**31),
                                             'frame':'body_FLU','actions':actions}
                task['perturbation_kind'] = kind
        return task

    def _sample_unfocused(self, env_id):
        if not self.queues[env_id]:
            self.queues[env_id] = list(range(len(self.pools[env_id])))
            self.rng[env_id].shuffle(self.queues[env_id])
        return copy.deepcopy(self.pools[env_id][self.queues[env_id].pop()])

    def plan(self, groups):
        result = [self.sample(self.env_ids[(self.cursor + i) % len(self.env_ids)]) for i in range(groups)]
        self.cursor = (self.cursor + groups) % len(self.env_ids)
        return result

    def state_dict(self):
        return {"manifest_hash": self.manifest_hash, "env_ids": self.env_ids, "cursor": self.cursor,
                "queues": copy.deepcopy(self.queues), "rng": {k: r.getstate() for k, r in self.rng.items()},
                "focus_cursors": copy.deepcopy(self.focus_cursors), "focus_queues": copy.deepcopy(self.focus_queues)}

    def load_state_dict(self, state):
        if state["manifest_hash"] != self.manifest_hash or tuple(state["env_ids"]) != self.env_ids:
            raise ContractError("Cannot restore task sampler with different data/environment mapping")
        self.cursor, self.queues = state["cursor"], copy.deepcopy(state["queues"])
        self.focus_cursors = copy.deepcopy(state.get('focus_cursors', {env: 0 for env in self.env_ids}))
        self.focus_queues = copy.deepcopy(state.get('focus_queues', {env: {} for env in self.env_ids}))
        for env, rng_state in state["rng"].items():
            self.rng[env].setstate(rng_state)
