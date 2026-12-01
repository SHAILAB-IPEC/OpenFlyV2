"""Atomic committed checkpoints; resume discards all in-flight simulator work."""
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from . import distributed as coordination
from .contracts import ContractError, NATIVE_ACTION_SPEC, NATIVE_STOP_THRESHOLD, canonical_json, digest


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prune_checkpoints(directory, keep_last):
    """After a successful commit, retain initialization and newest N checkpoints."""
    if keep_last is None:
        return
    if type(keep_last) is not int or keep_last < 2:
        raise ValueError("checkpoint_keep_last must be at least 2")
    paths = sorted(p for p in Path(directory).iterdir()
                   if re.fullmatch(r"checkpoint-\d{6}\.pt", p.name)
                   and p.is_file() and p.name != "checkpoint-000000.pt")
    for path in paths[:-keep_last]:
        path.unlink()


def rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if device.type != "cuda":
            raise ContractError("Cannot exactly resume CUDA RNG on CPU")
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def training_state(policy):
    return {name: parameter.detach().cpu().clone() for name, parameter in policy.trainable_named_parameters()}


def restore_training_state(policy, state):
    parameters = dict(policy.trainable_named_parameters())
    if set(state) != set(parameters):
        raise ContractError("Trainable parameter set changed")
    with torch.no_grad():
        for name, value in state.items():
            if value.shape != parameters[name].shape:
                raise ContractError(f"Shape changed: {name}")
            parameters[name].copy_(value.to(parameters[name]))


def restore_reference(policy, reference):
    if set(reference) != {"backend"}:
        raise ContractError("Legacy stop-head reference is incompatible with native actions")
    names = {name for name, p in policy.backend.named_parameters() if p.requires_grad}
    if set(reference["backend"]) != names:
        raise ContractError("Reference parameter set changed")
    target = dict(policy.reference_backend.named_parameters())
    with torch.no_grad():
        for name, value in reference["backend"].items():
            target[name].copy_(value.to(target[name]))


def save_checkpoint(path, policy, learner, sampler, *, iteration, run_id, metadata, extra=None):
    states = coordination.gather({"rng": rng_state(policy.backend.device), "sampler": sampler.state_dict()})
    error = None
    if coordination.rank() == 0:
        try:
            payload = {"format": "airbrain_flow_grpo_checkpoint_v2_native", "iteration": iteration,
                       "run_id": run_id, "metadata": metadata, "metadata_hash": digest(metadata),
                       "world_size": coordination.world_size(), "rank_states": states,
                       "trainable": training_state(policy), "reference": policy.reference_state(),
                       "optimizer": cpu_tree(learner.optimizer.state_dict()), "optimizer_steps": learner.update_step,
                       "action_spec": NATIVE_ACTION_SPEC, "extra": cpu_tree(extra or {})}
            atomic_save(payload, path)
        except Exception as exc:
            error = exc
    coordination.check_errors(error, "checkpoint commit")


def load_checkpoint(path, policy, learner, sampler, *, metadata, with_extra=False):
    # Only load trusted local artifacts produced by this training process.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload["format"] != "airbrain_flow_grpo_checkpoint_v2_native"
            or payload.get("action_spec") != NATIVE_ACTION_SPEC or payload["metadata_hash"] != digest(payload["metadata"])):
        raise ContractError("Checkpoint base/data/protocol/reward/sampler/config identity changed")
    saved_metadata = dict(payload["metadata"])
    migration_path = Path(__file__).resolve().parents[1] / 'eg_fpo_numeric_resume_migration.json'
    if saved_metadata != metadata and saved_metadata.get('algorithm') == 'eg_fpo' and migration_path.exists():
        migration = json.loads(migration_path.read_text())
        if (saved_metadata.get('rl_source_sha256') == migration['from_source_sha256']
                and metadata.get('rl_source_sha256') == migration['to_source_sha256']):
            saved_metadata['rl_source_sha256'] = metadata['rl_source_sha256']
    expanded = payload['world_size'] == 16 and coordination.world_size() == 32
    if expanded:
        from .eg_fpo_resume import validate_expansion
        expansion_path = Path(__file__).resolve().parents[1] / 'eg_fpo_expand32_migration.json'
        if not expansion_path.exists():
            raise ContractError('Missing explicit 16-to-32 migration')
        validate_expansion(payload, metadata, json.loads(expansion_path.read_text()))
    elif saved_metadata != metadata or payload["world_size"] != coordination.world_size():
        raise ContractError("Resume metadata/world size mismatch")
    restore_training_state(policy, payload["trainable"])
    restore_reference(policy, payload["reference"])
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.update_step = payload["optimizer_steps"]
    rank = coordination.rank()
    local = payload["rank_states"][rank if rank < payload['world_size'] else 0]
    sampler.load_state_dict(local["sampler"])
    if rank < payload['world_size']:
        restore_rng(local["rng"], policy.backend.device)
    else:
        seed = int(digest([payload['run_id'], payload['iteration'], 'expanded-rank', rank])[:15], 16)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    policy.backend.clear_cache()
    if with_extra:  # loop state beyond the model (e.g. the disaggregated learner's batch counter)
        return payload["iteration"], payload["run_id"], payload.get("extra", {})
    return payload["iteration"], payload["run_id"]


def export_policy(path, policy, *, metadata, stop_threshold=NATIVE_STOP_THRESHOLD):
    if stop_threshold != NATIVE_STOP_THRESHOLD:
        raise ValueError("Original OpenFLY stop threshold is fixed at 0.7")
    payload = {"format": "airbrain_flow_grpo_ode_v2_native", "metadata": metadata,
               "trainable": training_state(policy), "action_spec": NATIVE_ACTION_SPEC,
               "ode_steps": policy.sde.steps, "eta": 0.0, "stop_threshold": stop_threshold}
    if Path(path).exists():
        raise FileExistsError("Evaluation exports are immutable; use a new output path")
    atomic_save(payload, path)
