"""Synchronous training entrypoint, including explicit synthetic smoke mode."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
import yaml

from . import distributed as coordination
from .checkpoint import atomic_save, export_policy, load_checkpoint, save_checkpoint, prune_checkpoints
from .context import FrameStore
from .contracts import ContractError, NATIVE_ACTION_SPEC, NATIVE_STOP_THRESHOLD, REQUIRED_ENVS, canonical_json, digest, schema_hash
from .curriculum import validate_budget
from .env_client import EnvClient, HTTPTransport
from .env_pool import EnvPool, limit_rollout_worlds
from .flow_policy import FlowPolicy, OpenFLYBackend, ToyBackend
from .group_collector import GroupCollector
from .collect_batch import collect_groups
from .grpo import GRPOConfig, GRPOLearner
from .mock_env import MockTransport, make_mock_manifest
from .rewards import RewardConfig
from .sde_sampler import SDEConfig
from .eg_fpo import EGFPOConfig
from .eg_fpo_policy import EGFPOPolicy
from .eg_fpo_collector import EGFPOCollector
from .eg_fpo_learner import EGFPOLearner
from .task_sampler import TaskSampler

ROOT = Path(__file__).resolve().parents[1]


def synchronized(phase, function):
    value, error = None, None
    try:
        value = function()
    except Exception as exc:
        error = exc
    coordination.check_errors(error, phase)
    return value


def checkpoint_identity(path):
    """Content hash, not a mutable checkpoint directory name."""
    path = Path(path).resolve()
    files = sorted([*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin"),
                    *path.glob("*.json"), *path.glob("*.jinja")])
    if not files or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise FileNotFoundError(f"No model weights in {path}")
    h = hashlib.sha256()
    for file in files:
        h.update(file.name.encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def source_identity():
    paths = [path for directory in ("rl", "model", "inference")
             for path in (ROOT / directory).rglob("*.py")]
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def environment_metrics(tasks, summaries):
    result = {}
    for env in sorted({t["env_id"] for t in tasks}):
        groups = [g for g in summaries if g["env_id"] == env]
        scored = [g for g in groups if all(r is not None for r in g['rewards'])]
        rewards = [r for g in scored for r in g["rewards"]]
        result[env] = {"planned_groups": sum(t["env_id"] == env for t in tasks),
            "completed_groups": len(groups), "invalid_groups": 0,
            "member_retries": sum(len(g["metadata"]["failures"]) for g in groups),
            "environment_steps": sum(g["environment_steps"] for g in groups),
            "prefix_steps": sum(g["metadata"]["prefix_steps"] for g in groups),
            "sample_fraction": len(groups) / len(summaries),
            "unscored_groups": len(groups)-len(scored),
            "low_variance_groups": sum(int(np.std([r["total"] for r in g["rewards"]]) < 1e-5) for g in scored),
            "group_reward_variances": [float(np.var([r["total"] for r in g["rewards"]])) for g in scored],
            "valid_stop_rate": sum(r["valid_stop"] for r in rewards) / len(rewards) if rewards else None,
            "collision_rate": sum(r["collision"] for r in rewards) / len(rewards) if rewards else None}
        staged = [r['stages'] for r in rewards if 'stages' in r]
        turn_members = [r['stages'] for g in scored if g['metadata'].get('training_focus') == 'turn'
                        for r in g['rewards'] if 'stages' in r]
        if staged:
            result[env]['stage_metrics'] = {
                'turn_focus_members': len(turn_members),
                'turn_completion_rate': (sum(s['turns_completed'] > 0 for s in turn_members)/len(turn_members)
                                         if turn_members else None),
                'early_stop_rate': sum(s['early_stop'] for s in staged)/len(staged),
                'ready_but_timeout_rate': sum(s['ready_but_timeout'] for s in staged)/len(staged),
                'final_heading_mae_degrees': math.degrees(sum(abs(s['final_heading_error']) for s in staged)/len(staged))}
    return result


def load_backend(path, device, identity):
    from transformers import AutoProcessor
    from model.aerobrain import AeroBrain
    from inference.policy import _sync_special_token_ids
    model = AeroBrain.from_pretrained(path, local_files_only=True, dtype=torch.float32).to(device)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True,
                                              fix_mistral_regex=True)
    _sync_special_token_ids(model, processor)
    return OpenFLYBackend(model, processor, model_identity=identity)


def read_json(path):
    with open(path) as stream:
        return json.load(stream)


def runtime_actor_ids(config, world_size):
    count = config.get('rollout_actor_ranks', 1)
    if type(count) is not int or not 1 <= count <= world_size:
        raise ContractError('rollout_actor_ranks must be in [1, world_size]')
    return coordination.rollout_actor_ids(config, world_size)


def scene_owners(clients, worker_owners, scene, parallel_members=1):
    """Sorted actor ranks owning a world of this scene.

    A group leases up to `parallel_members` sessions from one world and runs any
    remaining members sequentially, so a single-session world (UnrealCV) still
    hosts complete groups. `parallel_members` is kept for call compatibility.
    """
    return sorted({worker_owners[c.caps['worker_id']] for c in clients if c.env_id == scene})


def plan_quota(sampler, env_ids, quota):
    """Interleave scenes round by round, giving each scene its own group count."""
    return [sampler.sample(env) for r in range(max(quota.values())) for env in env_ids if r < quota[env]]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/rl.yaml"))
    parser.add_argument("--profile", choices=["smoke", "full_8env"])
    parser.add_argument("--mock-dry-run", action="store_true", help="Synthetic worlds + toy model; never load a real checkpoint")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--updates", type=int, default=1, help="Additional complete iterations (bounded by default)")
    parser.add_argument("--output", default=str(ROOT / "outputs/rl/run"))
    parser.add_argument("--resume", help="Trusted committed RL checkpoint; reset all environments")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--manifest")
    parser.add_argument("--workers")
    parser.add_argument("--base-checkpoint")
    parser.add_argument("--budget", type=int, help="Explicit smaller task budget for infrastructure checks")
    return parser.parse_args(argv)


def resolve_config(args):
    with open(args.config) as stream:
        config = yaml.safe_load(stream)
    if config.get("version") != 1:
        raise ContractError("Unsupported RL config version")
    for argument, key in ((args.manifest, "manifest"), (args.workers, "workers"),
                          (args.base_checkpoint, "base_checkpoint")):
        if argument is not None:
            config[key] = argument
    if config.get("stop_warmup") or "stop_lr" in config["grpo"] or "beta_stop" in config["grpo"]:
        raise ContractError("Legacy stop-head configuration is incompatible; use native-action RL config")
    profile = args.profile or config["profile"]
    if profile not in {"smoke", "full_8env"}:
        raise ContractError("Unknown sampling profile")
    envs = list(REQUIRED_ENVS) if profile == "full_8env" else config["smoke_env_ids"]
    worlds = config.get("worlds_per_gpu", 1)
    if type(worlds) is not int or worlds < 1:
        raise ContractError("worlds_per_gpu must be a positive integer")
    groups_per_env = config.get("groups_per_environment", worlds)
    if type(groups_per_env) is not int or groups_per_env < 1:
        raise ContractError("groups_per_environment must be a positive integer")
    overrides = config.get("groups_per_environment_overrides") or {}
    if (not isinstance(overrides, dict) or not set(overrides) <= set(envs)
            or any(type(v) is not int or v < 1 for v in overrides.values())):
        raise ContractError("groups_per_environment_overrides must map known scenes to positive integers")
    quota = {env: overrides.get(env, groups_per_env) for env in envs}
    groups = sum(quota.values()) if profile == "full_8env" else config.get("smoke_groups_per_iteration", worlds)
    budget = config["budget_steps"] if args.budget is None else args.budget
    validate_budget(config["task_profile"], budget)
    eg_fpo = config.get('algorithm', 'flow_grpo') == 'eg_fpo'
    if config.get('algorithm', 'flow_grpo') not in ('flow_grpo', 'eg_fpo'):
        raise ContractError('Unknown RL algorithm')
    if config["group_size"] != (5 if eg_fpo else 4) or config["execute_horizon"] not in (1, 3, 12):
        raise ContractError("v1 config uses G=4 and m=1/3/12")
    if type(config.get("parallel_members", 4)) is not int or not 1 <= config.get("parallel_members", 4) <= 4:
        raise ContractError("parallel_members must be in [1, 4]")
    if groups < 1 or len(set(envs)) != len(envs) or not set(envs) <= set(REQUIRED_ENVS):
        raise ContractError("Invalid scene list/group quota")
    if args.updates < 0:
        raise ContractError("updates must be nonnegative")
    retention = config.get("checkpoint_keep_last")
    if retention is not None and (type(retention) is not int or retention < 2):
        raise ContractError("checkpoint_keep_last must be an integer >= 2")
    if config["horizon"] != 12:
        raise ContractError("Navigation v1 requires H=12")
    if config.get("deployment", "colocated_8gpu") not in {"colocated_8gpu", "separate", "single_gpu"}:
        raise ContractError("Unknown deployment profile")
    if config.get("deployment") == "single_gpu":
        if (int(os.environ.get("WORLD_SIZE", "1")) != 1 or len(envs) != 1
                or config.get("rollout_actor_ranks") != 1):
            raise ContractError("single_gpu requires one rank, one scene and one rollout actor")
    if config.get('rollout_assignment', 'scene_shards') not in {'scene_shards', 'replicated_scenes'}:
        raise ContractError('Unknown rollout assignment')
    wait, cap = config.get("actor_batch_wait_seconds", .25), config.get("actor_max_batch")
    if (isinstance(wait, bool) or not isinstance(wait, (int, float)) or not 0 <= wait <= 10
            or (cap is not None and (type(cap) is not int or cap < 1))):
        raise ContractError("actor_batch_wait_seconds must be in [0, 10]; actor_max_batch a positive integer or null")
    if config.get("stop_threshold", NATIVE_STOP_THRESHOLD) != NATIVE_STOP_THRESHOLD:
        raise ContractError("Original OpenFLY stop threshold is fixed at 0.7")
    if any(not math.isfinite(config[k]) or config[k] <= 0 for k in (
            "cpu_threads_per_rank", "rpc_timeout_seconds", "distributed_timeout_seconds")):
        raise ContractError("Thread counts and timeouts must be positive")
    SDEConfig(**config["sde"])
    if eg_fpo:
        eg_config = EGFPOConfig(**config['eg_fpo'])
        if eg_config.online_trajectories != 4 or config['execute_horizon'] != 1:
            raise ContractError('EG-FPO uses four online rollouts + one expert, executing the first action')
        if config['reward'].get('trajectory_mse_weight', 0) != 0:
            raise ContractError('EG-FPO must not silently retain the old trajectory MSE reward')
    else:
        GRPOConfig(**config["grpo"])
    RewardConfig(**config["reward"])
    if not eg_fpo and config["sde"]["eta"] <= 0:
        raise ContractError("Training requires positive SDE noise")
    config.update(profile=profile, env_ids=envs, groups_per_iteration=groups, budget_steps=budget,
                  group_quota=quota if profile == "full_8env" and overrides else None,
                  backend="mock" if args.mock_dry_run else "openfly")
    return config


def main(argv=None):
    args = parse_args(argv)
    config = resolve_config(args)
    if args.validate_config:
        required = ["manifest", "base_checkpoint", "workers"]
        missing = [] if args.mock_dry_run else [key for key in required if not config.get(key)]
        print(canonical_json({"status": "valid_template" if missing else "valid_config",
                              "missing_runtime_inputs": missing, "env_ids": config["env_ids"],
                              "groups": config["groups_per_iteration"], "schema_sha256": schema_hash(),
                              "producer_schema_vendored": True, "real_renderers_tested": False}))
        return
    if not args.mock_dry_run:
        required = ["manifest", "base_checkpoint", "workers"]
        if any(not config.get(key) for key in required):
            raise ContractError(f"Real run requires {required}; use --mock-dry-run for infrastructure validation")
    if args.device == "auto":
        device = torch.device("cpu" if args.mock_dry_run else f"cuda:{os.environ.get('LOCAL_RANK', '0')}")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a compute node or explicit CPU mock mode")
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{os.environ.get('LOCAL_RANK', '0')}")
    if (device.type == "cuda" and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) > 1
            and device.index != int(os.environ["LOCAL_RANK"])):
        raise ContractError("Each torchrun process must use its own LOCAL_RANK GPU")
    torch.set_num_threads(config.get("cpu_threads_per_rank", 1))
    coordination.initialize(device, config.get("distributed_timeout_seconds", 1800))
    actor_ids = runtime_actor_ids(config, coordination.world_size())
    actor_ranks = len(actor_ids)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output = Path(args.output).resolve()
    def prepare_output():
        if coordination.rank() == 0:
            if not args.resume and output.exists() and any(output.iterdir()):
                raise FileExistsError("Output is not empty; use a new directory or --resume")
            output.mkdir(parents=True, exist_ok=True)
    synchronized("output initialization", prepare_output)
    run_id = coordination.gather(uuid.uuid4().hex)[0]
    manifest = synchronized("manifest load", lambda: make_mock_manifest(config["env_ids"])
                            if args.mock_dry_run else read_json(config["manifest"]))
    sampler = synchronized("manifest audit", lambda: TaskSampler(manifest, config["env_ids"], seed,
                          full_8env=config["profile"] == "full_8env", real=not args.mock_dry_run))
    identity = synchronized("base checkpoint hash", lambda: "toy-policy-v1" if args.mock_dry_run else
                            checkpoint_identity(config["base_checkpoint"]) if coordination.rank() == 0 else None)
    identity = coordination.gather(identity)[0]
    backend = synchronized("model load", lambda: ToyBackend().to(device) if args.mock_dry_run
                           else load_backend(config["base_checkpoint"], device, identity))
    if backend.horizon != config["horizon"]:
        raise ContractError("Checkpoint action horizon differs from configuration")
    eg_fpo = config.get('algorithm') == 'eg_fpo'
    policy = synchronized("policy/reference initialization", lambda:
        EGFPOPolicy(backend, EGFPOConfig(**config['eg_fpo'])) if eg_fpo else FlowPolicy(backend, SDEConfig(**config["sde"])))
    store = FrameStore(config.get('frame_store_root', output / "frames"))
    # All ranks validate the registry; only designated actors acquire sessions.
    owned_envs = set(config["env_ids"])  # workers are cheap HTTP clients, not simulator launches
    worker_owners = {}
    def make_clients():
        if args.mock_dry_run:
            clients = []
            for env in config["env_ids"]:
                for world in range(config.get("worlds_per_gpu", 1)):
                    for vehicle in range(config.get("parallel_members", 4)):
                        world_id = f"mock-r{coordination.rank()}-{env}-{world}"
                        client = EnvClient(MockTransport(env, manifest["tasks"], worker_id=f"{world_id}-v{vehicle}"), env_id=env)
                        if "worlds_per_gpu" in config:
                            client.rollout_world_id = world_id
                        clients.append(client)
            return clients
        with open(config["workers"]) as stream:
            registry = yaml.safe_load(stream)
        gpu_by_worker = {}
        clients = []
        for entry in registry["workers"]:
            if entry["env_id"] not in owned_envs:
                continue
            expected_config = entry.get('config_hash', entry.get('config_sha256'))
            expected_asset = entry.get('asset_hash', entry.get('asset_sha256'))
            if not expected_config or not ({'asset_hash', 'asset_sha256'} & entry.keys()):
                raise ContractError("Pin worker config and declare asset hash (including explicit null) after calibration")
            client = EnvClient(HTTPTransport(entry["endpoint"], config.get("rpc_timeout_seconds", 30)), env_id=entry["env_id"])
            if (client.caps['worker_id'] != entry['worker_id'] or client.caps['config_sha256'] != expected_config
                    or client.caps['asset_sha256'] != expected_asset):
                raise ContractError("Worker identity/config/assets differ from registry")
            if "worlds_per_gpu" in config:
                gpu = entry.get("render_gpu", 0 if config.get("deployment") == "single_gpu" else None)
                if type(gpu) not in (int, str) or not str(gpu).strip():
                    raise ContractError("Declare render_gpu for each worker; use a node-qualified GPU ID across nodes")
                gpu_by_worker[entry["worker_id"]] = str(gpu)
            clients.append(client)
            if config.get('rollout_assignment') == 'replicated_scenes':
                owner = entry.get('actor_rank')
                if type(owner) is not int or owner not in actor_ids:
                    raise ContractError('Every replicated worker needs a valid actor_rank')
                worker_owners[client.caps['worker_id']] = owner
        if "worlds_per_gpu" in config:
            clients = limit_rollout_worlds(clients, gpu_by_worker, config["worlds_per_gpu"], config.get("parallel_members", 4))
            selected = {c.caps["worker_id"] for c in clients}
            for worker in set(worker_owners) - selected:
                del worker_owners[worker]
        if {c.env_id for c in clients} != set(config["env_ids"]):
            raise ContractError("Required scene missing from worker registry")
        if config.get('rollout_assignment') == 'replicated_scenes':
            # Every scene needs at least one actor holding a full group's worth of its
            # worlds; actors without a scene simply receive none of its groups.
            for scene in config['env_ids']:
                if not scene_owners(clients, worker_owners, scene, config.get("parallel_members", 4)):
                    raise ContractError(f'No rollout actor owns enough {scene} worlds for one group')
        return clients
    clients = synchronized("worker capabilities", make_clients)
    pool_clients = ([c for c in clients if worker_owners[c.caps['worker_id']] == coordination.rank()]
                    if worker_owners else clients)
    pool = EnvPool(pool_clients)
    learner = synchronized("learner initialization", lambda:
        EGFPOLearner(policy, EGFPOConfig(**config['eg_fpo'])) if eg_fpo else GRPOLearner(policy, GRPOConfig(**config["grpo"])))
    # Pin producer config/assets; omit transient sensor readiness. Producer
    # config_hash may include operational worker IDs, so keep that config fixed.
    metadata = {"backend": config["backend"], "base_identity": identity,
                "check_reset_images": config.get('check_reset_images', True),
                "compute_dtype": "float32",
                "numerical_policy": "fp32_no_tf32_sampled_prefix_v1",
                "rl_source_sha256": source_identity(), "torch_version": str(torch.__version__),
                "deployment": config.get("deployment", "colocated_8gpu"),
                "base_checkpoint": str(Path(config["base_checkpoint"]).resolve()) if config.get("base_checkpoint") and not args.mock_dry_run else None,
                "manifest_sha256": sampler.manifest_hash, "schema_sha256": schema_hash(),
                "action_spec": NATIVE_ACTION_SPEC, "seed": seed,
                "profile": config["profile"], "env_ids": config["env_ids"], "group_size": config["group_size"],
                "groups_per_iteration": config["groups_per_iteration"], "budget_steps": config["budget_steps"],
                "execute_horizon": config["execute_horizon"], "task_profile": config["task_profile"],
                "parallel_members": config.get("parallel_members", 4),
                "rollout_actor_ranks": actor_ranks,
                "rollout_actor_rank_ids": actor_ids,
                "rollout_assignment": config.get('rollout_assignment', 'scene_shards'),
                "rollout_worker_owners": worker_owners,
                "reward": config["reward"], "sde": config["sde"], "grpo": config["grpo"],
                "normalizer_source_sha256": hashlib.sha256((ROOT / "inference/preprocessing.py").read_bytes()).hexdigest(),
                "environments": [c.checkpoint_identity()
                                 for c in sorted(clients, key=lambda c: (c.env_id, c.caps["worker_id"]))]}
    if eg_fpo:
        metadata.update(algorithm='eg_fpo', eg_fpo=config['eg_fpo'], eg_reward=config['eg_reward'])
    if len(set(coordination.gather(digest(metadata)))) != 1:
        raise ContractError("Ranks loaded different data/config/assets")
    iteration = 0
    if args.resume:
        iteration, run_id = synchronized("resume", lambda: load_checkpoint(args.resume, policy, learner, sampler, metadata=metadata))
    coordination.assert_equal_weights(policy)
    collector_class = EGFPOCollector if eg_fpo else GroupCollector
    collector = collector_class(policy, pool, store, group_size=config["group_size"],
                 execute_horizon=config["execute_horizon"], reward_config=RewardConfig(**config["reward"]),
                 parallel_members=config.get("parallel_members", 4), require_reward=not args.collect_only,
                 check_reset_images=config.get('check_reset_images', True),
                 **({'eg_reward': config['eg_reward']} if eg_fpo else {}))
    if not args.resume and not args.collect_only:
        save_checkpoint(output / "checkpoint-000000.pt", policy, learner, sampler,
                        iteration=0, run_id=run_id, metadata=metadata)
    def log_metadata():
        if coordination.rank() == 0:
            (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            eligible = [{"env_id": env, "training_tasks": len(sampler.pools[env])} for env in sampler.env_ids]
            excluded = [{"task_id": t["task_id"], "reason": "held_out_split" if t["split"] != "train" else "outside_profile"}
                        for t in manifest["tasks"] if t["split"] != "train" or t["env_id"] not in sampler.env_ids]
            (output / "task_audit.json").write_text(json.dumps({"eligible": eligible, "excluded": excluded}, indent=2) + "\n")
    synchronized("metadata log", log_metadata)
    for _ in range(args.updates):
        iteration_started = time.monotonic()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        tasks = (plan_quota(sampler, config["env_ids"], config["group_quota"]) if config.get("group_quota")
                 else sampler.plan(config["groups_per_iteration"]))
        if worker_owners:
            owners = {scene: scene_owners(clients, worker_owners, scene, config.get("parallel_members", 4))
                      for scene in config["env_ids"]}
            route = coordination.route_groups([t["env_id"] for t in tasks], owners)
        else:
            route = [coordination.group_actor_rank(config, actor_ids, i, t["env_id"]) for i, t in enumerate(tasks)]
        if config.get('frame_store_root') and any(owner != i % coordination.world_size() for i, owner in enumerate(route)):
            raise ContractError('Local images require matching actor and learner rank ownership')
        policy_version = f"{run_id}/policy-{iteration}"
        groups = []
        def discard_uncommitted_rollouts():
            # A killed iteration may have published only some groups. Never let
            # those files masquerade as newly collected groups after resume.
            if coordination.rank() == 0:
                for path in (output / 'rollouts').glob(f'iter{iteration:06d}-group*.pt'):
                    path.unlink()
        synchronized('discard uncommitted rollouts', discard_uncommitted_rollouts)
        def collect_local():
            if coordination.rank() not in actor_ids:
                return
            # Replicated actors have disjoint worker pools; scene shards retain
            # the original one-actor-per-scene behavior.
            owned = [(i, t) for i, t in enumerate(tasks) if route[i] == coordination.rank()]
            dropped = {}
            try:
                if eg_fpo:
                    collected = {index: collector.collect(task, run_id=run_id, iteration=iteration,
                        group_index=index, policy_version=policy_version, profile=config['task_profile'],
                        budget=config['budget_steps'], seed=seed) for index, task in owned}
                else:
                    collected = collect_groups(collector, owned, run_id=run_id, iteration=iteration,
                    policy_version=policy_version, profile=config['task_profile'], budget=config['budget_steps'], seed=seed,
                    max_wait=config.get('actor_batch_wait_seconds', .25), max_batch=config.get('actor_max_batch'),
                    dropped=dropped)
            except Exception as error:
                record = {'iteration': iteration, 'status': 'invalid_batch_no_update',
                          'planned_groups': [i for i, _ in owned], 'error_type': type(error).__name__, 'error': str(error)}
                with (output / f'failures-rank{coordination.rank()}.jsonl').open('a') as stream:
                    stream.write(canonical_json(record) + '\n')
                raise
            for index, group in collected.items():
                atomic_save(group, output / "rollouts" / f"iter{iteration:06d}-group{index:03d}.pt")
            # An incomplete group (e.g. a reset outside the calibrated image tolerance
            # after retries) is dropped whole; the other groups still train.
            for index, reason in dropped.items():
                record = {'iteration': iteration, 'status': 'dropped_incomplete_group', 'group': index,
                          'env_id': tasks[index]['env_id'], 'error': reason}
                with (output / f'failures-rank{coordination.rank()}.jsonl').open('a') as stream:
                    stream.write(canonical_json(record) + '\n')
        synchronized("complete group collection", collect_local)
        sampling_seconds = time.monotonic() - iteration_started
        # Shared output storage transfers complete groups to balanced learner
        # ranks; no in-flight history/image objects participate in collectives.
        kept = [i for i in range(len(tasks)) if (output / 'rollouts' / f'iter{iteration:06d}-group{i:03d}.pt').exists()]
        if len(tasks) - len(kept) > config.get('max_dropped_group_fraction', .25) * len(tasks):
            raise ContractError(f'{len(tasks) - len(kept)} of {len(tasks)} groups incomplete; not updating on a skewed batch')
        groups = synchronized('load learner groups', lambda: [torch.load(
            output / 'rollouts' / f'iter{iteration:06d}-group{i:03d}.pt', map_location='cpu', weights_only=False)
            for i in kept if i % coordination.world_size() == coordination.rank()])
        summaries = coordination.gather([g.summary() for g in groups])
        result = {"iteration": iteration, "synthetic": args.mock_dry_run,
                  "sampling_seconds": sampling_seconds,
                  "learner_group_counts": [len(batch) for batch in summaries],
                  "planned_groups": len(tasks), "dropped_groups": sorted(set(range(len(tasks))) - set(kept)),
                  "groups": [g for batch in summaries for g in batch]}
        result["environments"] = environment_metrics([tasks[i] for i in kept], result["groups"])
        if not args.collect_only:
            result["learner"] = learner.update(groups, policy_version=policy_version,
                expected_groups=len(kept), expected_envs=[tasks[i]["env_id"] for i in kept])
        iteration += 1
        if not args.collect_only:
            save_checkpoint(output / f"checkpoint-{iteration:06d}.pt", policy, learner, sampler,
                            iteration=iteration, run_id=run_id, metadata=metadata)
            synchronized('checkpoint retention', lambda: prune_checkpoints(output, config.get('checkpoint_keep_last'))
                         if coordination.rank() == 0 else None)
        result['iteration_seconds'] = time.monotonic() - iteration_started
        result['completed_at_unix'] = time.time()
        if device.type == 'cuda':
            result['cuda_memory'] = {'allocated_peak_bytes': torch.cuda.max_memory_allocated(device),
                                    'reserved_peak_bytes': torch.cuda.max_memory_reserved(device),
                                    'allocated_end_bytes': torch.cuda.memory_allocated(device)}
        def log_iteration():
            if coordination.rank() == 0:
                with (output / "metrics.jsonl").open("a") as stream:
                    stream.write(canonical_json(result) + "\n")
                print(canonical_json({"iteration": iteration, "synthetic": args.mock_dry_run,
                     "groups": len(result["groups"]), "trajectories": sum(len(g["rewards"]) for g in result["groups"]),
                     "learner": result.get("learner"), "output": str(output)}), flush=True)
        synchronized("iteration log", log_iteration)
    if not args.collect_only:
        synchronized("ODE export", lambda: export_policy(output / f"policy-{iteration:06d}.pt", policy,
                        metadata=metadata, stop_threshold=config.get("stop_threshold", NATIVE_STOP_THRESHOLD)) if coordination.rank() == 0 else None)
    if coordination.active():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
