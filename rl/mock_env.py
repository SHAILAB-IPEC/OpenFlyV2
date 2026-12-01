"""Deterministic test world, NOT AirSim/GS/UE or a navigation quality benchmark."""
import base64
import copy
import io
import math
import threading

import numpy as np
from PIL import Image

from . import CONTRACT_VERSION
from .contracts import ContractError, digest, mock_schema_hash as schema_hash, validate_action, validate_schema


def make_mock_manifest(env_ids):
    tasks = []
    for env in env_ids:
        for i in range(4):
            tasks.append({"task_id": f"{env}/task{i}", "env_id": env, "split": "train",
                          "trajectory_id": f"mock://{env}/route{i}", "task_manifest_ref": "mock/train",
                          "anchor": {"mode": "episode_start"}, "instruction": "Approach the red landmark and stop.",
                          "start": [0, 0, 0, 0], "goal": [30 + i * 2, 0, 0]})
    return {"tasks": tasks, "official_test_trajectory_ids": ["mock://held-out/route"],
            "provenance": "synthetic mock; no real navigation claims"}


class MockTransport:
    def __init__(self, env_id, tasks, *, worker_id=None, scale=1.0):
        self.env_id, self.scale = env_id, float(scale)
        self.worker_id = worker_id or f"mock-{env_id}"
        self.tasks = {t["task_id"]: t for t in tasks if t["env_id"] == env_id}
        self.session = None
        self.session_counter = self.attempt_counter = 0
        self.receipts = {}
        self.lock = threading.RLock()
        self.physical_steps = 0
        self.caps = {
            "contract_version": CONTRACT_VERSION, "schema_sha256": schema_hash(),
            "worker_id": self.worker_id, "env_id": env_id, "scene_id": env_id,
            "simulator_backend": "mock", "simulator_version": "mock-v1", "max_active_sessions": 1,
            "config_sha256": digest([env_id, scale, "mock-v1"]), "asset_sha256": digest("synthetic-assets"),
            "supported_task_profiles": ["full_task", "approach_task", "fixed_probe"],
            "coordinate_contract": {"id": "mock-FLU", "body_axes": "FLU", "yaw_unit": "radian",
                                    "length_unit": "mock_wire_unit", "dataset_to_wire_scale": scale,
                                    "wire_to_renderer_transform": {"kind": "identity"}},
            "sensors": {"camera_spec": {"width": 16, "height": 16}, "color_order": "RGB",
                        "collision": True, "target_geometry": True},
            "anchor_modes": ["episode_start", "replay_prefix"],
        }

    def request(self, method, path, payload=None):
        with self.lock:
            if method == "GET" and path == "/rl/v1/capabilities":
                return copy.deepcopy(self.caps)
            request_id = payload["request_id"]
            fingerprint = digest([method, path, payload])
            if request_id in self.receipts:
                old_fingerprint, reply = self.receipts[request_id]
                if old_fingerprint != fingerprint:
                    return self.error("REQUEST_CONFLICT")
                return copy.deepcopy(reply)
            try:
                reply = self._dispatch(path, payload)
            except (ValueError, KeyError) as error:
                reply = self.error("INVALID_REQUEST", str(error))
            self.receipts[request_id] = (fingerprint, copy.deepcopy(reply))
            return reply

    def error(self, code, message=None):
        return {"error": {"code": code, "message": message or code, "retryable": code == "SIM_BUSY",
                          "action_applied": False, "attempt_valid": self.session is not None}}

    def _dispatch(self, path, p):
        base = {"contract_version": CONTRACT_VERSION, "request_id": p["request_id"]}
        if path == "/rl/v1/sessions":
            validate_schema("CreateRequest", p)
            if p["env_id"] != self.env_id or p["config_sha256"] != self.caps["config_sha256"]:
                return self.error("ENV_MISMATCH")
            if self.session is not None:
                return self.error("SIM_BUSY")
            self.session_counter += 1
            self.session = f"{self.worker_id}-s{self.session_counter}"
            self.active = False
            return dict(base, session_id=self.session, config_sha256=self.caps["config_sha256"])
        if self.session is None or path.rsplit("/", 1)[0] != f"/rl/v1/sessions/{self.session}":
            return self.error("SESSION_MISMATCH")
        if path.endswith("/close"):
            validate_schema("CloseRequest", p)
            if p["session_id"] != self.session:
                return self.error("SESSION_MISMATCH")
            reply = dict(base, session_id=self.session, closed=True)
            self.session, self.active = None, False
            return reply
        if path.endswith("/reset"):
            validate_schema("ResetRequest", p)
            if p["env_id"] != self.env_id or p["task_id"] not in self.tasks:
                return self.error("ENV_MISMATCH")
            task = self.tasks[p["task_id"]]
            if task["split"] != "train" or p["task_manifest_ref"] != task["task_manifest_ref"]:
                return self.error("TASK_MISMATCH")
            self.task, self.request_payload = task, copy.deepcopy(p)
            self.pose = np.asarray(task["start"], dtype=float).copy()
            self.pose[:3] *= self.scale
            self.origin = self.pose.copy()
            self.goal = np.asarray(task["goal"], dtype=float) * self.scale
            self.rollout_step = self.episode_step = 0
            self.collision = False
            self.external_event = None
            self.attempt_counter += 1
            self.attempt = f"{self.session}-a{self.attempt_counter}"
            mode = p["anchor"]["mode"]
            trace = []
            if mode == "replay_prefix":
                prefix = task.get("prefixes", {}).get(p["anchor"].get("prefix_ref"))
                if prefix is None or digest(prefix) != p["anchor"].get("prefix_sha256"):
                    return self.error("PREFIX_MISMATCH")
                for action in prefix:
                    before, pose_before = self.observe(), self.pose.copy().tolist()
                    self.move(validate_action(action))
                    index = self.episode_step
                    self.episode_step += 1
                    trace.append({"observation_before": before, "observation_after": self.observe(),
                                  "episode_step_before": index, "episode_step_after": index + 1,
                                  "execution": {"requested_action": action, "executed_action": action,
                                                "pose_before": pose_before, "pose_after": self.pose.tolist()}})
                    if self.collision or action[-1]:
                        return self.error("INVALID_PREFIX")
            elif mode != "episode_start":
                return self.error("UNSUPPORTED_ANCHOR")
            profile_limit = {"full_task": 200, "approach_task": 32, "fixed_probe": 16}[p["task_profile"]]
            self.budget = min(p["budget_steps"], profile_limit, 200 - self.episode_step)
            if self.budget < 1:
                return self.error("INVALID_BUDGET")
            self.active = True
            return dict(base, session_id=self.session, attempt_id=self.attempt, group_id=p["group_id"],
                        member_id=p["member_id"], effective_budget_steps=self.budget, rollout_step=0,
                        episode_step=self.episode_step, observation=self.observe(), privileged=self.privileged(),
                        replay_trace=trace, anchor_fingerprint=digest([self.pose.tolist(), self.episode_step,
                            p["environment_seed"], self.caps["config_sha256"], p["perturbation_spec"]]),
                        provenance={"simulator_backend": "mock", "prefix_steps": len(trace),
                                    "config_sha256": self.caps["config_sha256"], "asset_sha256": self.caps["asset_sha256"]})
        if path.endswith("/step"):
            validate_schema("StepRequest", p)
            if not self.active or p["attempt_id"] != self.attempt:
                return self.error("ATTEMPT_MISMATCH")
            if p["expected_step_index"] != self.rollout_step:
                return self.error("STEP_CONFLICT")
            for key in ("group_id", "member_id", "policy_version"):
                if p[key] != self.request_payload[key]:
                    return self.error("IDENTITY_MISMATCH")
            try:
                action = validate_action(p["action"])
            except ContractError as error:
                return self.error("INVALID_ACTION", str(error))
            before = self.pose.copy().tolist()
            self.move(action)
            self.rollout_step += 1
            self.episode_step += 1
            perturb = self.request_payload.get("perturbation_spec")
            if perturb and self.rollout_step == perturb["step"]:
                self.pose[3] += float(perturb.get("yaw", 0))
                self.pose[1] += float(perturb.get("lateral", 0)) * self.scale
                self.pose[3] = (self.pose[3] + math.pi) % (2 * math.pi) - math.pi
                self.external_event = perturb["id"]
            reason = ("collision" if self.collision else "stop" if action[-1] else
                      ("probe_end" if self.request_payload["task_profile"] == "fixed_probe" else "task_timeout")
                      if self.rollout_step >= self.budget else None)
            self.active = reason is None
            return dict(base, **{key: p[key] for key in
                                  ("session_id", "attempt_id", "group_id", "member_id", "policy_version")},
                        before_step=self.rollout_step - 1, after_step=self.rollout_step, episode_step=self.episode_step,
                        observation=self.observe(), privileged=self.privileged(),
                        execution={"requested_action": action, "executed_action": action,
                                   "pose_before": before, "pose_after": self.pose.tolist()},
                        lifecycle={"task_terminated": reason in ("stop", "collision"),
                                   "task_truncated": reason == "task_timeout", "rollout_complete": reason is not None,
                                   "terminal_reason": reason},
                        diagnostics={"image_valid": True, "action_applied": True, "timings": {},
                                     "simulator_version": "mock-v1"})
        return self.error("UNKNOWN_ENDPOINT")

    def move(self, action):
        self.physical_steps += 1
        if action[-1]:
            return
        dx, dy, dz, yaw, _ = action
        old_yaw = self.pose[3]
        self.pose[0] += dx * math.cos(old_yaw) - dy * math.sin(old_yaw)
        self.pose[1] += dx * math.sin(old_yaw) + dy * math.cos(old_yaw)
        self.pose[2] += dz
        self.pose[3] = (old_yaw + yaw + math.pi) % (2 * math.pi) - math.pi
        self.collision = self.collision or bool(np.linalg.norm(self.pose[:2]) > 100 * self.scale)

    def observe(self):
        relative = self.pose - self.origin
        yaw = self.origin[3]
        x, y = relative[:2]
        relative[0], relative[1] = x * math.cos(yaw) + y * math.sin(yaw), -x * math.sin(yaw) + y * math.cos(yaw)
        relative[3] = (relative[3] + math.pi) % (2 * math.pi) - math.pi
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[..., 0] = int(abs(self.pose[0] / self.scale) * 5) % 256
        rgb[..., 1] = int((self.pose[3] + math.pi) * 30) % 256
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        return {"images_base64": {"front": base64.b64encode(stream.getvalue()).decode()},
                "relative_state": relative.tolist(), "instruction": self.task["instruction"],
                "frame_id": f"frame-{self.episode_step}", "camera_spec": self.caps["sensors"]["camera_spec"]}

    def privileged(self):
        delta = self.goal - self.pose[:3]
        distance = float(np.linalg.norm(delta[:2]))
        return {"target_geometry": {"bearing": math.atan2(delta[1], delta[0]), "camera_heading": self.pose[3]},
                "endpoint": self.goal.tolist(), "ordered_targets": ["mock_goal"],
                "stage_evidence": {"required_complete": True, "alignment_allowed": True,
                                   "external_perturbation_id": self.external_event},
                "distance_components": {"task_remaining": distance, "goal_region": distance},
                "collision_this_step": self.collision, "collision_ever": self.collision,
                "per_field_validity": {k: True for k in ("target_geometry", "distance_components", "stage_evidence", "collision")},
                "per_field_source": {k: "synthetic_mock" for k in ("target_geometry", "distance_components", "stage_evidence", "collision")}}
