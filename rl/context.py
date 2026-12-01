"""Only confirmed execution enters model history. GT is never in this module."""
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile

from .contracts import ContractError, decode_rgb, digest, finite_vector, validate_action


class FrameStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, encoded):
        _, data = decode_rgb(encoded)
        key = hashlib.sha256(data).hexdigest()
        path = self.root / f"{key}.png"
        if not path.exists():
            fd, temporary = tempfile.mkstemp(prefix=".frame-", dir=self.root)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return str(path)


@dataclass(frozen=True)
class ActorObservation:
    instruction: str
    relative_state: tuple
    frame_path: str
    env_id: str


@dataclass(frozen=True)
class HistoryEntry:
    before: ActorObservation
    executed_action: tuple          # dataset xyz + explicit stop, suitable for legacy MAM encoder
    after: ActorObservation


@dataclass(frozen=True)
class ActorContext:
    observation: ActorObservation
    history: tuple[HistoryEntry, ...]


def actor_observation(wire, env_id, store, scale):
    state = finite_vector(wire["relative_state"], 4, "relative_state").copy()
    state[:3] /= scale
    if not isinstance(wire["instruction"], str):
        raise ContractError("Instruction must be text")
    return ActorObservation(wire["instruction"], tuple(state.tolist()),
                            store.put(wire["images_base64"]["front"]), env_id)


class ExecutionHistory:
    def __init__(self, env_id, store, scale=1.0):
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("History requires a finite positive coordinate scale")
        self.env_id, self.store, self.scale = env_id, store, scale
        self.entries = []
        self.current = None

    def convert(self, wire):
        return actor_observation(wire, self.env_id, self.store, self.scale)

    def reset(self, reply):
        self.entries.clear()
        trace = reply["replay_trace"]
        if trace and "episode_step" in trace[0]:
            if len(trace) != reply["episode_step"] + 1 or trace[0]["execution"] is not None:
                raise ContractError("Producer replay must start with original observation and contain every prefix step")
            self.current = self.convert(trace[0]["observation"])
            for index, record in enumerate(trace):
                if record["episode_step"] != index:
                    raise ContractError("Non-contiguous producer replay")
                if index:
                    if record["execution"] is None or record["execution"]["executed_action"] is None:
                        raise ContractError("Prefix lacks measured execution")
                    self._append(self.convert(record["observation"]), record["execution"]["executed_action"])
            observation = self.convert(reply["observation"])
            if self.current != observation and not reply["provenance"].get("external_events"):
                raise ContractError("Anchor observation differs from replay tail")
            for event in reply["provenance"].get("external_events", []):
                receipt = event["receipt"]
                if receipt["execution"]["executed_action"] is None:
                    raise ContractError("Perturbation lacks measured execution")
                self._append(self.convert(receipt["observation"]), receipt["execution"]["executed_action"])
            if self.current != observation:
                raise ContractError("Perturbed observation differs from execution history")
            self.current = observation
            return
        if len(reply["replay_trace"]) != reply["episode_step"]:
            raise ContractError("Anchor reset requires complete original-episode history")
        self.current = None
        for index, step in enumerate(reply["replay_trace"]):
            if step["episode_step_before"] != index or step["episode_step_after"] != index + 1:
                raise ContractError("Non-contiguous prefix replay")
            before, after = self.convert(step["observation_before"]), self.convert(step["observation_after"])
            if self.current is not None and before != self.current:
                raise ContractError("Discontinuous prefix observations")
            self.current = before
            self._append(after, step["execution"]["executed_action"])
        observation = self.convert(reply["observation"])
        if self.current is not None and self.current != observation:
            raise ContractError("Anchor observation differs from replay tail")
        self.current = observation

    def _append(self, after, action):
        action = validate_action(action)
        raw = tuple(x / self.scale for x in action[:3]) + (action[4],)
        self.entries.append(HistoryEntry(self.current, raw, after))
        self.current = after

    def commit(self, reply):
        if self.current is None:
            raise ContractError("History has not been reset")
        if reply["diagnostics"]["action_applied"] is not True or reply["diagnostics"]["image_valid"] is not True:
            raise ContractError("Cannot commit unconfirmed motion")
        self._append(self.convert(reply["observation"]), reply["execution"]["executed_action"])

    def snapshot(self):
        if self.current is None:
            raise ContractError("History has not been reset")
        return ActorContext(self.current, tuple(self.entries))

    def fingerprint(self):
        def obs(item):
            return (item.instruction, item.relative_state, Path(item.frame_path).stem, item.env_id)
        return digest({"observation": obs(self.current), "history": [
            (obs(entry.before), entry.executed_action, obs(entry.after)) for entry in self.entries]})


class ResetImageMismatch(ContractError):
    """A reset has not reproduced the calibrated image; no action may use it."""


def compare_reset_contexts(first, other, tolerance=None, *, check_images=True):
    """Compare every original frame/state/action; retain both actual histories."""
    import numpy as np
    from PIL import Image
    tolerance = tolerance or {}
    allowed = {'position', 'yaw', 'action', 'image_mae', 'image_p99'}
    if set(tolerance) - allowed or any(not math.isfinite(v) or v < 0 for v in tolerance.values()):
        raise ContractError('Invalid calibrated reset tolerance')
    if len(first.history) != len(other.history):
        raise ContractError('Group prefix lengths differ')
    pairs = [(first.observation, other.observation)]
    for a, b in zip(first.history, other.history):
        if not np.allclose(a.executed_action, b.executed_action, atol=tolerance.get('action', 0.), rtol=0):
            raise ContractError('Group prefix executed actions differ')
        pairs.extend([(a.before, b.before), (a.after, b.after)])
    for a, b in pairs:
        if a.env_id != b.env_id or a.instruction != b.instruction:
            raise ContractError('Group actor identities differ')
        delta = np.asarray(a.relative_state) - np.asarray(b.relative_state)
        yaw = abs((delta[3] + math.pi) % (2*math.pi) - math.pi)
        if np.max(np.abs(delta[:3])) > tolerance.get('position', 0.) or yaw > tolerance.get('yaw', 0.):
            raise ContractError('Group reset states exceed calibrated tolerance')
        if Path(a.frame_path).stem != Path(b.frame_path).stem:
            with Image.open(a.frame_path) as im:
                x = np.asarray(im).astype(np.float32)
            with Image.open(b.frame_path) as im:
                y = np.asarray(im).astype(np.float32)
            if x.shape != y.shape:
                raise ContractError('Group camera dimensions differ')
            if not check_images:
                continue
            error = np.abs(x-y)
            mae, p99 = float(error.mean()), float(np.percentile(error, 99))
            if mae > tolerance.get('image_mae', 0.) or p99 > tolerance.get('image_p99', 0.):
                raise ResetImageMismatch(
                    f'Group reset images exceed calibrated tolerance: env={a.env_id}, '
                    f'mae={mae:.6g}/{tolerance.get("image_mae", 0.)}, '
                    f'p99={p99:.6g}/{tolerance.get("image_p99", 0.)}, '
                    f'first={a.frame_path}, other={b.frame_path}')
