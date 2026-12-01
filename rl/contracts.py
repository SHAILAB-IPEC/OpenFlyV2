"""Producer wire schema plus an explicitly separate legacy synthetic test schema."""
import base64
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import CONTRACT_VERSION

SCHEMA_PATH = Path(__file__).parent / "protocol" / "rl_env_v1.schema.json"
REQUIRED_ENVS = ("env_airsim_18", "env_airsim_26", "env_airsim_sh", "env_gs_ecust",
                 "env_gs_nwpu02", "env_gs_sjtu01", "env_gs_sjtu02", "env_ue_smallcity")


class ContractError(ValueError):
    pass


class InfrastructureError(RuntimeError):
    """No reward may be fabricated for this failure."""
    def __init__(self, message, *, code="SIM_UNAVAILABLE", action_applied="unknown"):
        super().__init__(message)
        self.code, self.action_applied = code, action_applied


class BusyError(InfrastructureError):
    pass


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@lru_cache(maxsize=1)
def schema_hash():
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()


def mock_schema_hash():
    return hashlib.sha256(SCHEMA_PATH.with_name("internal_mock_v1.schema.json").read_bytes()).hexdigest()


@lru_cache(maxsize=32)
def _validator(kind, producer=False):
    from jsonschema import Draft202012Validator
    path = SCHEMA_PATH if producer else SCHEMA_PATH.with_name("internal_mock_v1.schema.json")
    schema = json.loads(path.read_text())
    return Draft202012Validator({"$ref": f"#/$defs/{kind}", "$defs": schema["$defs"]})


def validate_schema(kind, payload, *, producer=False):
    try:
        canonical_json(payload)
        _validator(kind, producer).validate(payload)
    except Exception as error:
        # Keep wire validation errors out of model/infra retry handling.
        raise ContractError(f"Invalid {kind}: {error}") from error


def finite_vector(value, size, name):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ContractError(f"Invalid {name}") from error
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ContractError(f"{name} must contain {size} finite numbers")
    return array


def validate_action(value):
    action = finite_vector(value, 5, "action")
    if action[4] not in (0, 1) or (action[4] == 1 and np.any(action[:4] != 0)):
        raise ContractError("INVALID_ACTION: stop must be binary and stop=1 requires zero motion")
    return action.tolist()


def canonical_action(raw_xyz, *, stop=False, scale=1.0):
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("Invalid dataset_to_wire_scale")
    if stop:
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    dx, dy, dz = finite_vector(raw_xyz, 3, "raw action")
    yaw = math.atan2(dy, dx) if dx != 0 else 0.0
    return validate_action([dx * scale, dy * scale, dz * scale, yaw, 0.0])


# Match inference.policy.AeroBrainPolicy: decoded last coordinate > 0.7
# zeroes xyz; an exactly zero native xyz action also means stop.
NATIVE_STOP_THRESHOLD = 0.7
NATIVE_ACTION_SPEC = "openfly_hx4_stop_gt_0.7_zero_xyz/v1"


def native_action(row, *, scale=1.0, rollout_z_enabled=True):
    values = finite_vector(row, 4, "decoded native action")
    stop = bool(values[3] > NATIVE_STOP_THRESHOLD or np.all(values[:3] == 0))
    xyz = values[:3].copy()
    if not rollout_z_enabled:
        xyz[2] = 0.0
    # Determine stop before simulator z constraints, as the legacy actor does.
    return canonical_action(xyz, stop=stop, scale=scale)


def native_action_chunk(raw_chunk, execute_horizon, *, scale=1.0, rollout_z_enabled=True):
    """Convert a decoded chunk and discard its unexecuted tail after the first stop."""
    raw = np.asarray(raw_chunk)
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != 4 or not 1 <= execute_horizon <= raw.shape[1]:
        raise ContractError("Expected one decoded Hx4 action chunk")
    actions = []
    for row in raw[0, :execute_horizon]:
        action = native_action(row, scale=scale, rollout_z_enabled=rollout_z_enabled)
        actions.append(action)
        if action[-1]:
            break
    return actions


def decode_rgb(encoded):
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError("Expected RGB PNG")
            image.load()
            return np.asarray(image).copy(), data
    except Exception as error:
        raise InfrastructureError(f"Invalid camera image: {error}", code="IMAGE_INVALID") from error


def validate_capabilities(caps, *, env_id=None, expected_hash=None):
    producer = "config_hash" in caps
    validate_schema("Capabilities", caps, producer=producer)
    if caps["schema_sha256"] != (expected_hash or (schema_hash() if producer else mock_schema_hash())):
        raise ContractError("Producer schema hash differs; reconcile/vend schema before connecting")
    if env_id is not None and caps["env_id"] != env_id:
        raise ContractError("ENV_MISMATCH")
    coordinate = caps["coordinate_contract"]
    if coordinate["body_axes"] != "FLU" or coordinate["yaw_unit"] != "radian":
        raise ContractError("Unsupported coordinate convention")
    if coordinate["dataset_to_wire_scale"] <= 0:
        raise ContractError("Invalid coordinate scale")
    if producer:
        if caps["sensors"].get("color_order") != "RGB":
            raise ContractError("Producer must return RGB")
        # Sensors are initially false/camera=None until the first reset. Check
        # actual per-field validity before any policy action, not at startup.
    else:
        if caps.get("simulator_backend") != "mock":
            raise ContractError("Consumer draft is only supported for synthetic mocks")
        for signal in ("collision", "target_geometry"):
            if caps["sensors"].get(signal) is not True:
                raise ContractError(f"Required sensor unavailable: {signal}")
    if caps["max_active_sessions"] != 1:
        raise ContractError("v1 endpoint must identify one isolated world")


def validate_lifecycle(lifecycle):
    reason = lifecycle["terminal_reason"]
    expected = {
        None: (False, False, False), "stop": (True, False, True),
        "collision": (True, False, True), "task_timeout": (False, True, True),
        "probe_end": (False, False, True),
    }
    actual = tuple(lifecycle[k] for k in ("task_terminated", "task_truncated", "rollout_complete"))
    if reason not in expected or actual != expected[reason]:
        raise ContractError("Contradictory lifecycle flags")
