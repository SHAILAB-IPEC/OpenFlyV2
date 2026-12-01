"""Bounded HTTP retries reuse the exact request ID and payload."""
import http.client
import json
import socket
import urllib.error
import urllib.request
import uuid

from . import CONTRACT_VERSION
from .contracts import (BusyError, ContractError, InfrastructureError, canonical_json,
                        validate_action, validate_capabilities, validate_lifecycle, validate_schema)


class HTTPTransport:
    def __init__(self, endpoint, timeout=30.0):
        if timeout <= 0:
            raise ValueError("RPC timeout must be positive")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def request(self, method, path, payload=None):
        data = None if payload is None else canonical_json(payload).encode()
        request = urllib.request.Request(self.endpoint + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            raw = error.read()
            if not raw:
                if error.code >= 500:
                    raise InfrastructureError(f"HTTP {error.code}") from error
                raise ContractError(f"HTTP {error.code}") from error
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError,
                http.client.HTTPException) as error:
            # HTTPException covers IncompleteRead: the env server died mid-reply (v13 stability run,
            # before that node's GPU driver failed). Infrastructure, so the group is dropped and the
            # actor keeps running instead of crashing and burning its restart budget.
            raise InfrastructureError(f"Transport failed: {error!r}") from error
        try:
            return json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, UnicodeDecodeError) as error:
            raise InfrastructureError("Malformed/lost response; action outcome unknown") from error


# What a restarted worker behind the same endpoint must keep (refresh). Only the
# deployment-level configuration hash (ports, scratch paths) may change.
STABLE_IDENTITY = ("contract_version", "schema_sha256", "worker_id", "env_id", "scene_id", "simulator_backend",
                   "env_hash", "asset_hash", "asset_sha256", "coordinate_contract", "max_active_sessions")


def _stable(caps):
    determinism = caps.get("determinism") or {}
    return ({key: caps.get(key) for key in STABLE_IDENTITY},
            (caps.get("sensors") or {}).get("point_cloud_asset_hash"),
            determinism.get("world"), determinism.get("action_constraints"))


class EnvClient:
    def __init__(self, transport, *, env_id, retries=1, expected_schema=None):
        if retries not in (0, 1):
            raise ValueError("Transport retries must be bounded to zero or one")
        self.transport, self.env_id, self.retries = transport, env_id, retries
        self.expected_schema = expected_schema
        self._adopt(self._call("GET", "/rl/v1/capabilities"))
        self.generation = 0

    def _adopt(self, caps):
        validate_capabilities(caps, env_id=self.env_id, expected_hash=self.expected_schema)
        self.caps = caps
        self.producer = "config_hash" in self.caps
        self.wire_caps = dict(self.caps)
        if self.producer:
            # Internal aliases never go onto the wire. Original capabilities
            # and strict producer schema remain available for audit.
            self.caps = dict(self.caps, config_sha256=self.caps["config_hash"],
                             asset_sha256=self.caps["asset_hash"], simulator_version=self.caps["simulator_backend"])

    def refresh(self):
        """Re-read capabilities after the worker behind this endpoint was restarted.

        Returns True when the worker is a new instance (its configuration hash
        changed, e.g. new simulator port or scratch directory). Worker/scene/asset/
        coordinate/schema/world identity must be unchanged, otherwise ContractError
        and this client keeps its old capabilities. Transport failures raise
        InfrastructureError (worker still down).
        """
        caps = self._call("GET", "/rl/v1/capabilities")
        if _stable(caps) != _stable(self.wire_caps):
            raise ContractError(f"Worker {self.wire_caps.get('worker_id')} restarted with a different identity")
        changed = caps.get("config_hash", caps.get("config_sha256")) != self.caps["config_sha256"]
        if changed:
            self._adopt(caps)
            self.generation += 1
        return changed

    def checkpoint_identity(self):
        identity = {key: self.caps[key] for key in ('env_id', 'config_sha256', 'asset_sha256',
                                                   'coordinate_contract', 'simulator_version')}
        if self.producer:
            # Sensor readiness and camera_spec change after the first reset;
            # pin configuration/assets, not that transient startup state.
            identity.update(env_hash=self.caps['env_hash'],
                            point_cloud_asset_hash=self.caps['sensors'].get('point_cloud_asset_hash'),
                            action_constraints=self.caps['determinism'].get('action_constraints'))
        else:
            identity['sensors'] = self.caps['sensors']
        return identity

    def _call(self, method, path, payload=None):
        for retry in range(self.retries + 1):
            try:
                reply = self.transport.request(method, path, payload)
            except InfrastructureError:
                if retry == self.retries:
                    raise
                continue
            if "error" in reply:
                producer = getattr(self, "producer", "contract_version" in reply)
                validate_schema("ErrorReply" if producer else "Error", reply, producer=producer)
                error = reply["error"]
                code = error["code"]
                if code == "SIM_BUSY":
                    raise BusyError(error.get("message", code), code=code, action_applied=False)
                if code in {"SIM_UNAVAILABLE", "IMAGE_INVALID", "ACTION_OUTCOME_UNKNOWN", "EXECUTION_UNKNOWN",
                            "INVALID_RECEIPT", "SERVER_RESTART"}:
                    raise InfrastructureError(error.get("message", code), code=code,
                                              action_applied=error.get("action_applied", "unknown"))
                raise ContractError(f"{code}: {error.get('message', '')}")
            return reply
        raise AssertionError("unreachable")

    def post(self, path, kind, payload):
        payload = dict(payload, contract_version=CONTRACT_VERSION)
        payload.setdefault("request_id", uuid.uuid4().hex)
        validate_schema(kind + "Request", payload, producer=self.producer)
        reply = self._call("POST", path, payload)
        validate_schema(kind + "Reply", reply, producer=self.producer)
        if reply["request_id"] != payload["request_id"]:
            raise ContractError("Reply request identity mismatch")
        return reply

    def create(self):
        required = {"required_config_hash": self.caps["config_sha256"], "required_schema_sha256": self.caps["schema_sha256"]} \
            if self.producer else {"config_sha256": self.caps["config_sha256"]}
        reply = self.post("/rl/v1/sessions", "Create", dict(env_id=self.env_id, **required))
        if reply["config_hash" if self.producer else "config_sha256"] != self.caps["config_sha256"]:
            raise ContractError("Worker changed configuration")
        if self.producer:
            validate_capabilities(reply["capabilities"], env_id=self.env_id)
            for key in ("worker_id", "env_hash", "asset_hash", "coordinate_contract"):
                if reply["capabilities"][key] != self.wire_caps[key]:
                    raise ContractError(f"Create changed {key}")
        return EnvSession(self, reply["session_id"])


class EnvSession:
    def __init__(self, client, session_id):
        self.client, self.session_id = client, session_id
        self.path = f"/rl/v1/sessions/{session_id}"
        self.attempt_id = None
        self.finished = True

    def reset(self, payload):
        payload = dict(payload)
        if self.client.producer:
            payload["member_id"] = str(payload["member_id"])
            if payload["task_profile"] == "fixed_probe":
                payload["task_profile"] = "probe"
        reply = self.client.post(self.path + "/reset", "Reset", dict(payload, env_id=self.client.env_id))
        if reply["session_id"] != self.session_id:
            raise ContractError("Wrong session in reset")
        for key in ("group_id", "member_id"):
            if reply[key] != payload[key]:
                raise ContractError(f"Wrong {key} in reset")
        limit = {"approach_task": 32, "full_task": 200, "probe": 200}[payload["task_profile"]] \
            if self.client.producer else 200
        expected_budget = min(payload["budget_steps"], limit - reply["episode_step"])
        if self.client.producer and payload["task_profile"] == "probe":
            expected_budget = min(expected_budget, 16)
        if expected_budget <= 0 or reply["effective_budget_steps"] != expected_budget:
            raise ContractError("Reset changed the agreed remaining budget")
        if self.client.producer:
            provenance = reply["provenance"]
            if (provenance.get("schema_sha256") != self.client.caps["schema_sha256"]
                    or provenance.get("coordinate_contract") != self.client.caps["coordinate_contract"]
                    or reply["policy_version"] != payload["policy_version"]):
                raise ContractError("Reset changed schema/coordinates/policy")
            for key in ("environment_seed", "policy_seed", "reward_version"):
                if provenance.get(key) != payload[key]:
                    raise ContractError(f"Reset changed {key}")
            if provenance.get("split") not in {"train", "val", "mock"}:
                raise ContractError("Invalid producer dataset split")
            reply["provenance"] = dict(provenance, config_sha256=provenance["config_hash"],
                                       asset_sha256=self.client.caps["asset_sha256"])
        for key in ("config_sha256", "asset_sha256"):
            if reply["provenance"].get(key) != self.client.caps[key]:
                raise ContractError(f"Reset changed {key}")
        camera = self.client.caps["sensors"]["camera_spec"]
        if camera is not None and reply["observation"]["camera_spec"] != camera:
            raise ContractError("Reset camera differs from capabilities")
        self.camera = reply["observation"]["camera_spec"]
        self.attempt_id, self.step_index = reply["attempt_id"], 0
        self.episode_step = reply["episode_step"]
        self.identity = {key: payload[key] for key in ("group_id", "member_id", "policy_version")}
        self.finished = False
        return reply

    def step(self, action):
        if self.finished or self.attempt_id is None:
            raise ContractError("Attempt is not active")
        payload = dict(self.identity, session_id=self.session_id, attempt_id=self.attempt_id,
                       expected_step_index=self.step_index, action=validate_action(action))
        reply = self.client.post(self.path + "/step", "Step", payload)
        for key in ("session_id", "attempt_id", "group_id", "member_id", "policy_version"):
            if reply[key] != payload[key]:
                raise ContractError(f"Wrong {key} in step reply")
        if (reply["before_step"] != self.step_index or reply["after_step"] != self.step_index + 1
                or reply["episode_step"] != self.episode_step + 1):
            raise ContractError("Invalid step counters")
        if reply["execution"]["requested_action"] != payload["action"]:
            raise ContractError("Receipt does not identify requested action")
        if reply["execution"]["executed_action"] is None:
            raise InfrastructureError("Producer has no measured executed action; enable native pose readback", code="INVALID_RECEIPT")
        validate_action(reply["execution"]["executed_action"])
        if reply["diagnostics"]["action_applied"] is not True:
            raise InfrastructureError("Action outcome not confirmed")
        if reply["diagnostics"]["image_valid"] is not True:
            raise InfrastructureError("Invalid observation", code="IMAGE_INVALID")
        validate_lifecycle(reply["lifecycle"])
        if reply["observation"]["camera_spec"] != self.camera:
            raise ContractError("Step camera differs from capabilities")
        stopped = bool(payload["action"][-1])
        reason = reply["lifecycle"]["terminal_reason"]
        if ((stopped and reason not in {"stop", "collision"}) or (reason == "stop" and not stopped)
                or reply["execution"]["executed_action"][-1] != payload["action"][-1]):
            raise ContractError("Stop action and execution lifecycle disagree")
        self.step_index, self.episode_step = reply["after_step"], reply["episode_step"]
        self.finished = reply["lifecycle"]["rollout_complete"]
        return reply

    def close(self):
        reply = self.client.post(self.path + "/close", "Close", {} if self.client.producer else {"session_id": self.session_id})
        if reply["session_id"] != self.session_id:
            raise ContractError("Wrong session in close reply")
        self.finished = True
        return reply
