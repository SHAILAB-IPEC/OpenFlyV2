"""Batch model inference over independent sessions; concurrent environment I/O."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter

import torch

from .buffer import Member, PrimitiveStep, RolloutGroup
from .context import ExecutionHistory, ResetImageMismatch, compare_reset_contexts
from .contracts import ContractError, InfrastructureError, native_action_chunk, digest
from .group_stats import group_advantages
from .rewards import RewardConfig, evidence, score_trajectory, trajectory_mse


class IncompleteGroup(InfrastructureError):
    pass


class GroupCancelled(Exception):
    """The batch this group belonged to was closed (straggler cutoff); its worlds are released."""


def seed_for(*parts):
    return int(digest(parts)[:15], 16)


def target_turn_stage(task, initial):
    """The group's target turn stage: the chosen training anchor's turn_stage_index, else
    the first turn stage at or after the anchor's observed stage (None if there is none)."""
    for entry in task.get('training_anchors', []):
        if entry.get('anchor') == task.get('anchor') and entry.get('turn_stage_index') is not None:
            return entry['turn_stage_index']
    stages = ((task.get('reward_spec') or {}).get('stage_plan') or {}).get('stages', [])
    start = initial.stage_index if initial is not None and initial.stage_index is not None else 0
    return next((k for k in range(start, len(stages)) if stages[k]['kind'] == 'turn'), None)


class GroupCollector:
    def __init__(self, policy, pool, store, *, group_size=4, execute_horizon=1,
                 reward_config=RewardConfig(), member_retries=1, parallel_members=4, require_reward=True,
                 check_reset_images=True):
        if type(check_reset_images) is not bool:
            raise ValueError('check_reset_images must be a boolean')
        self.check_reset_images = check_reset_images
        if group_size not in (4, 5) or execute_horizon not in (1, 3, 12):
            raise ValueError("v1 requires G=4 and m=1, m=3 or m=12")
        if execute_horizon > policy.backend.horizon or member_retries not in (0, 1):
            raise ValueError("Invalid horizon/retry budget")
        if type(parallel_members) is not int or not 1 <= parallel_members <= group_size:
            raise ValueError("parallel_members must be in [1, G]")
        self.policy, self.pool, self.store = policy, pool, store
        self.group_size, self.m, self.parallel_members = group_size, execute_horizon, parallel_members
        self.reward_config, self.member_retries = reward_config, member_retries
        self.require_reward = require_reward

    def collect(self, task, *, run_id, iteration, group_index, policy_version,
                profile="approach_task", budget=32, seed=0, cancel=None):
        group_id = f"{run_id}/{iteration}/{group_index}"
        env_seed = seed_for(seed, iteration, group_index, task["task_id"], "environment")
        sampler_version = self._sampler_version()
        members, failures, batch_sizes = {}, [], []
        started = perf_counter()
        if self.reward_config.trajectory_mse_weight > 0:
            reference = task.get('reference_positions')
            if reference is None:
                raise ContractError("Enabled trajectory MSE requires task reference_positions")
            # Validate GT before acquiring a world or executing any rollout.
            trajectory_mse([[0., 0., 0.]], reference, [1])
        with self.pool.acquire_many(task["env_id"], self.parallel_members) as sessions:
            acquired = perf_counter()
            caps = sessions[0].client.caps
            condition_keys = ("env_id", "asset_sha256", "coordinate_contract", "simulator_version")
            for session in sessions:
                other = session.client.caps
                if any(other[k] != caps[k] for k in condition_keys):
                    raise ContractError("Group worker replicas have different calibrated conditions")
                wire_profile = "probe" if session.client.producer and profile == "fixed_probe" else profile
                if wire_profile not in other["supported_task_profiles"] or task["anchor"]["mode"] not in other["anchor_modes"]:
                    raise ContractError("Worker does not support requested task/anchor profile")
            scale = caps["coordinate_contract"]["dataset_to_wire_scale"]
            payloads = [dict(task_id=task["task_id"], task_manifest_ref=task["task_manifest_ref"],
                group_id=group_id, member_id=i, policy_version=policy_version, reward_version=self._reward_version(),
                environment_seed=env_seed, policy_seed=seed_for(seed, iteration, group_index, task["task_id"], i, "policy"),
                task_profile=profile, budget_steps=budget, anchor=task["anchor"], perturbation_spec=task.get("perturbation_spec"))
                for i in range(self.group_size)]
            pending = list(range(self.group_size))
            active, retries = {}, {i: 0 for i in pending}
            expected_condition = None
            first_context = None

            def record_failure(member_id, session, error):
                failures.append({"member_id": member_id, "retry": retries[member_id],
                                 "attempt_id": session.attempt_id, "error": str(error)})
                if retries[member_id] >= self.member_retries:
                    raise IncompleteGroup(f"Discard entire {group_id}: {failures}") from error
                retries[member_id] += 1

            # Threads only touch isolated sessions. All model calls, state
            # commits, RNG streams and rewards remain on this collector thread.
            with ThreadPoolExecutor(max_workers=len(sessions), thread_name_prefix="rl-env") as executor:
                free = list(sessions)
                while pending or active:
                    if cancel is not None and cancel():
                        raise GroupCancelled(f"{group_id} cancelled")
                    resets = []
                    while free and pending:
                        session, member_id = free.pop(0), pending.pop(0)
                        resets.append((member_id, session, executor.submit(self._start_member, session, payloads[member_id], scale, task)))
                    for member_id, session, future in resets:
                        try:
                            state = future.result()
                        except InfrastructureError as error:
                            record_failure(member_id, session, error)
                            pending.insert(0, member_id)
                            free.append(session)
                            continue
                        condition = (state["reply"]["anchor_fingerprint"],
                                     state["reply"]["effective_budget_steps"],
                                     digest(state["reply"]["observation"]["camera_spec"]),
                                     state["reply"]["provenance"].get("condition_config_hash"))
                        if expected_condition is not None and condition != expected_condition:
                            raise ContractError("Group reset/history/budget conditions differ")
                        expected_condition = condition
                        if first_context is not None:
                            try:
                                compare_reset_contexts(first_context, state['history'].snapshot(), task.get('reset_tolerance'),
                                                       check_images=self.check_reset_images)
                            except ResetImageMismatch as error:
                                # Render history may not have settled after a
                                # teleport. Discard this reset before inference,
                                # retry the same member/seed once, and still
                                # require the original calibrated tolerance.
                                record_failure(member_id, session, error)
                                pending.insert(0, member_id)
                                free.append(session)
                                continue
                        else:
                            first_context = state['history'].snapshot()
                        active[member_id] = state
                    needing = [i for i in sorted(active) if not active[i]["queue"]]
                    if needing:
                        tick = perf_counter()
                        contexts = [active[i]["history"].snapshot() for i in needing]
                        generators = [active[i]["generator"] for i in needing]
                        history_seeds = [seed_for(env_seed, len(active[i]["decisions"]), "history") for i in needing]
                        decisions = self._decide(contexts, generators, policy_version, history_seeds,
                                                 [active[i] for i in needing], task)
                        elapsed = perf_counter() - tick
                        batch_sizes.append(len(needing))
                        for i, decision in zip(needing, decisions, strict=True):
                            state = active[i]
                            state["timings"]["inference_seconds"] += elapsed / len(needing)
                            state["decisions"].append(decision)
                            state["queue"] = self._action_queue(decision, state, task, scale, caps)
                    steps = [(i, executor.submit(self._step, active[i]["session"], active[i]["queue"][0]))
                             for i in sorted(active)]
                    for member_id, future in steps:
                        state = active[member_id]
                        try:
                            receipt, elapsed = future.result()
                            signal = self._evidence(receipt, scale, task, pose=receipt["execution"]["pose_after"],
                                                    perturbation_id=state['perturbation_id'])
                            state["history"].commit(receipt)
                        except InfrastructureError as error:
                            record_failure(member_id, state["session"], error)
                            free.append(state["session"])
                            del active[member_id]
                            pending.insert(0, member_id)
                            continue
                        state["timings"]["step_rpc_seconds"] += elapsed
                        state["queue"].pop(0)
                        state["signals"].append(signal)
                        state["decisions"][-1].primitive_indices.append(len(state["primitives"]))
                        state["primitives"].append(PrimitiveStep(receipt, len(state["decisions"]) - 1))
                        if state["session"].finished:
                            members[member_id] = self._finish_member(state)
                            free.append(state["session"])
                            del active[member_id]
                        elif len(state["primitives"]) >= state["reply"]["effective_budget_steps"]:
                            raise ContractError("Server did not finish at the agreed budget")
        ordered = [members[i] for i in range(self.group_size)]
        group = RolloutGroup(group_id, task["task_id"], task["env_id"], policy_version,
                             self._reward_version(), sampler_version, ordered)
        group.advantages = (self._advantages([m.reward["total"] for m in ordered])
                            if all(m.reward is not None for m in ordered) else None)
        group.metadata = {"environment_seed": env_seed, "failures": failures,
            "rollout_z_enabled": caps.get('determinism', {}).get('action_constraints', {}).get('rollout_z_enabled', True),
            "training_focus": task.get('training_focus'), "anchor": task['anchor'],
            "perturbation_kind": task.get("perturbation_kind"), "perturbation_spec": task.get("perturbation_spec"),
            "collection_seconds": perf_counter() - started, "worker_acquire_seconds": acquired - started,
            "parallel_sessions": len(sessions), "model_batch_sizes": batch_sizes,
            "profile": profile, "execute_horizon": self.m,
            "config_sha256": caps["config_sha256"], "asset_sha256": caps["asset_sha256"],
            "schema_sha256": caps["schema_sha256"], "coordinate_contract": caps["coordinate_contract"],
            "prefix_steps": sum(m.reset_provenance.get("prefix_steps", 0) for m in ordered),
            "condition_hash": digest([task, profile, budget, caps["config_sha256"], caps["asset_sha256"],
                                      env_seed, policy_version, self._reward_version(), sampler_version])}
        return group

    def _reward_version(self):
        return self.reward_config.version

    def _sampler_version(self):
        return digest(asdict(self.policy.sde))

    def _decide(self, contexts, generators, policy_version, history_seeds, states, task):
        return self.policy.decide_batch(contexts, generators, policy_version, history_seeds=history_seeds)

    def _advantages(self, returns):
        return group_advantages(returns, expected_size=self.group_size)

    def _score(self, *args, **kwargs):
        return score_trajectory(*args, **kwargs)

    def _action_queue(self, decision, state, task, scale, caps):
        return native_action_chunk(decision.raw_chunk, self.m, scale=scale,
            rollout_z_enabled=caps.get('determinism', {}).get('action_constraints', {}).get('rollout_z_enabled', True))

    def _evidence(self, reply, scale, task, *, pose=None, perturbation_id=None):
        try:
            return evidence(reply['privileged'], scale, pose=pose, camera=reply['observation']['camera_spec'],
                            specification=task.get('reward_spec'), perturbation_id=perturbation_id)
        except ContractError:
            if self.require_reward:
                raise
            return None  # Diagnostic collect-only, never eligible for a learner update.

    def _start_member(self, session, payload, scale, task):
        started = perf_counter()
        reply = session.reset(payload)
        if session.client.producer and task.get('split') is not None and reply['provenance'].get('split') != task['split']:
            raise ContractError('Reset dataset split differs from audited task')
        history = ExecutionHistory(session.client.env_id, self.store, scale)
        history.reset(reply)
        pose = task.get('start_pose')
        if reply['replay_trace'] and 'episode_step' in reply['replay_trace'][0]:
            executed = [r['execution'] for r in reply['replay_trace'] if r['execution'] is not None]
            if executed:
                pose = executed[-1]['pose_after']
        external = reply['provenance'].get('external_events', [])
        perturbation_id = digest(payload['perturbation_spec']) if external else None
        if external:
            pose = external[-1]['receipt']['execution']['pose_after']
        initial = self._evidence(reply, scale, task, pose=pose, perturbation_id=perturbation_id)
        if reply['privileged']['collision_ever'] is True:
            raise ContractError("Invalid collided anchor")
        focus = {}
        if self.reward_config.version == 'navigation_stages_v3':
            focus = {"focus": task.get('training_focus'), "turn_stage": target_turn_stage(task, initial)}
        return {**focus, "session": session, "payload": payload, "reply": reply, "history": history,
                "reference_positions": task.get('reference_positions'), "coordinate_scale": scale,
                "history_fingerprint": history.fingerprint(), "initial": initial,
                "perturbation_id": perturbation_id,
                "generator": torch.Generator(device=self.policy.backend.device).manual_seed(payload["policy_seed"]),
                "decisions": [], "primitives": [], "signals": [], "queue": [],
                "timings": {"reset_and_replay_seconds": perf_counter() - started,
                            "inference_seconds": 0., "step_rpc_seconds": 0.}}

    @staticmethod
    def _step(session, action):
        started = perf_counter()
        receipt = session.step(action)
        return receipt, perf_counter() - started

    def _finish_member(self, state):
        p, r = state["payload"], state["reply"]
        mse_args = {}
        if self.reward_config.trajectory_mse_weight > 0:
            mse_args = {
                'reference_positions': state['reference_positions'],
                'positions': [[x / state['coordinate_scale'] for x in step.receipt['execution']['pose_after'][:3]]
                              for step in state['primitives']],
                'episode_steps': [step.receipt['episode_step'] for step in state['primitives']]}
        reward = self._score(state["initial"], state["signals"],
            state["primitives"][-1].receipt["lifecycle"]["terminal_reason"],
            profile=p["task_profile"], config=self.reward_config,
            **mse_args,
            **{k: state[k] for k in ("focus", "turn_stage") if k in state}) if state['initial'] is not None and all(
                s is not None for s in state['signals']) else None
        return Member(p["member_id"], p["policy_seed"], r["attempt_id"], state["decisions"],
                      state["primitives"], reward, r["anchor_fingerprint"], state["history_fingerprint"],
                      r["effective_budget_steps"], r["provenance"], state["timings"])
