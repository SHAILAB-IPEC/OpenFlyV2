"""Small synchronous coordinator, usable with CPU/Gloo and CUDA/NCCL."""
from datetime import timedelta
import hashlib
import os

import torch
import torch.distributed as dist


def rollout_actor_ids(config, world):
    """Allow a batching actor on the first GPU of each physical node."""
    count = config.get('rollout_actor_ranks', 1)
    ids = config.get('rollout_actor_rank_ids', list(range(count)))
    if (not isinstance(ids, list) or len(ids) != count
            or any(type(rank_id) is not int or not 0 <= rank_id < world for rank_id in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('rollout_actor_rank_ids must be unique in-range ranks, matching rollout_actor_ranks')
    return ids


def route_groups(group_envs, owners_by_env):
    """k-th group of a scene goes to that scene's k-th owning actor (round robin).

    With every actor owning every scene this equals the replicated-scenes rule
    below; it also lets a scene with fewer copies (e.g. one UE world per node)
    receive groups only on the actors that host it.
    """
    seen, route = {}, []
    for env in group_envs:
        owners = owners_by_env.get(env)
        if not owners:
            raise ValueError(f'No rollout actor owns a world for {env}')
        route.append(owners[seen.get(env, 0) % len(owners)])
        seen[env] = seen.get(env, 0) + 1
    return route


def group_actor_rank(config, actors, group_index, env_id):
    if config.get('rollout_assignment', 'scene_shards') == 'replicated_scenes':
        return actors[(group_index // len(config['env_ids'])) % len(actors)]
    return actors[config['env_ids'].index(env_id) % len(actors)]


def active():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if active() else 0


def world_size():
    return dist.get_world_size() if active() else 1


def initialize(device, timeout_seconds=1800):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not active():
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                timeout=timedelta(seconds=timeout_seconds))


def gather(value):
    if not active():
        return [value]
    values = [None] * world_size()
    dist.all_gather_object(values, value)
    return values


def check_errors(error, phase):
    errors = gather(None if error is None else f"rank {rank()}: {type(error).__name__}: {error}")
    if any(item is not None for item in errors):
        raise RuntimeError(f"All ranks abort {phase}: {errors}") from error


def tensor_state_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        result.update(str((name, tuple(tensor.shape), str(tensor.dtype))).encode())
        result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def policy_digest(policy):
    return tensor_state_digest(dict(policy.trainable_named_parameters()))


def assert_equal_weights(policy):
    hashes = gather(policy_digest(policy))
    if len(set(hashes)) != 1:
        raise RuntimeError(f"Model replicas diverged: {hashes}")
    return hashes[0]
