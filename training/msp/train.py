"""Train capacity-matched probes on a shared, complete frozen feature cache."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .common import (ARMS, SPLITS, atomic_json, digest, extraction_shards, normalized_targets,
                     prediction_metrics, verify_splits)
from .distributed import (average_gradients, average_values, barrier, initialize,
                          rank_world, synchronize_parameters)
from .head import MotionPredictionHead, probe_loss


def load_features(bundle):
    bundle = Path(bundle)
    manifest = json.loads((bundle/"manifest.json").read_text())
    if digest(bundle/"samples.npz") != manifest["samples_sha256"]:
        raise ValueError("Prepared samples changed")
    rows = dict(np.load(bundle/"samples.npz", allow_pickle=False))
    verify_splits(rows)
    paths = sorted((bundle/"features").glob("env-*/part-*/manifest.json"))
    if not paths:
        raise ValueError("No extracted feature cache")
    seen, tensors, reference, checksums = np.zeros(len(rows["label"]), bool), {}, None, {}
    bundle_checksum, assignment = digest(bundle/"manifest.json"), None
    for path in paths:
        cache = json.loads(path.read_text())
        if not cache["complete"]:
            raise ValueError(f"Incomplete feature partition: {path}")
        identity = {key: value for key, value in cache["identity"].items()
                    if key not in ("environment", "shard_index")}
        if identity["bundle_sha256"] != bundle_checksum:
            raise ValueError("Feature cache belongs to another experiment")
        if reference is not None and identity != reference:
            raise ValueError("Feature partitions have different checkpoint/preprocessing provenance")
        if reference is None:
            reference = identity
            assignment = extraction_shards(rows, identity.get("num_shards", 1))
        partition_rows = 0
        for shard in cache["shards"]:
            source = path.parent/shard["file"]
            if digest(source) != shard["sha256"]:
                raise ValueError(f"Feature shard checksum differs: {source}")
            checksums[str(source.relative_to(bundle))] = shard["sha256"]
            batch = load_file(str(source))
            ids = batch.pop("row_id").numpy()
            if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
                    (ids < 0).any() or (ids >= len(seen)).any() or len(np.unique(ids)) != len(ids) or seen[ids].any()):
                raise ValueError("Invalid or duplicate feature row IDs")
            if len(ids) != shard["rows"]:
                raise ValueError("Feature shard row count differs")
            if (not np.all(rows["environment"][ids] == cache["identity"]["environment"]) or
                    not np.all(assignment[ids] == cache["identity"]["shard_index"])):
                raise ValueError("Feature row IDs belong to a different extraction partition")
            partition_rows += len(ids)
            if set(batch) != {"hidden", "states", "history", "history_mask"}:
                raise ValueError("Unknown feature schema")
            if not np.array_equal(batch["history_mask"].numpy(), rows["past_mask"][ids]):
                raise ValueError("Cached history mask differs from causal preparation")
            for key, value in batch.items():
                if len(value) != len(ids) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid cached {key}")
                if key not in tensors:
                    tensors[key] = torch.empty((len(seen), *value.shape[1:]), dtype=value.dtype)
                if value.shape[1:] != tensors[key].shape[1:]:
                    raise ValueError("Feature dimensions differ between partitions")
                tensors[key][torch.from_numpy(ids)] = value
            seen[ids] = True
        if partition_rows != cache["rows"]:
            raise ValueError("Completed feature partition row count differs")
    if not seen.all():
        raise ValueError(f"Missing frozen features for {int((~seen).sum())} samples")
    fingerprint = digest(bundle/"manifest.json") + ":" + hashlib.sha256(
        json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    return manifest, rows, tensors, fingerprint


def tensor_batch(features, indices, device):
    index = torch.as_tensor(indices, dtype=torch.long)
    return {key: value[index].to(device, dtype=torch.bool if key == "history_mask" else torch.float32)
            for key, value in features.items()}


@torch.inference_mode()
def predict(model, features, ids, rows, statistics, shift, device, batch_size):
    model.eval()
    probabilities, coefficients = [], []
    for begin in range(0, len(ids), batch_size):
        batch = tensor_batch(features, ids[begin:begin+batch_size], device)
        logits, regression = model(batch["hidden"], batch["states"], batch["history"], batch["history_mask"])
        probabilities.append((logits+shift).softmax(-1).cpu().numpy())
        coefficients.append(regression.cpu().numpy())
    probabilities, coefficients = np.concatenate(probabilities), np.concatenate(coefficients)
    scales = np.asarray(statistics["length_scale"])[rows["environment"][ids]]
    coefficients[..., 0] *= scales[:, None]
    coefficients[..., 1] *= statistics["angle_scale"]
    actual = coefficients[np.arange(len(ids)), probabilities.argmax(-1)]
    oracle = coefficients[np.arange(len(ids)), rows["label"][ids]]
    model.train()
    return probabilities, actual, oracle


def balanced_batch(pools, size, proportions, rng):
    quotas = np.asarray(proportions)*size
    counts = np.floor(quotas).astype(int)
    counts[np.argsort(-(quotas-counts), kind="stable")[:size-counts.sum()]] += 1
    batch = np.concatenate([rng.choice(pool, int(n), replace=len(pool) < n)
                            for pool, n in zip(pools, counts)])
    rng.shuffle(batch)
    return batch, counts/size


def run(options):
    if (options.steps < 1 or options.batch_size < 4 or options.eval_every < 1 or
            options.lr <= 0 or options.threads < 1 or not 0 <= options.history_dropout < 1):
        raise ValueError("Invalid head training settings")
    torch.set_num_threads(options.threads)
    rank, world = rank_world()
    lead = rank == 0
    if options.batch_size % world:
        raise ValueError("Global batch size must divide evenly across all ranks")
    print(f"DISTRIBUTED_READY rank={rank} world_size={world} device={options.device} "
          f"global_batch={options.batch_size} local_batch={options.batch_size//world}", flush=True)
    bundle = Path(options.bundle).resolve()
    manifest, rows, features, fingerprint = load_features(bundle)
    train_ids, val_ids, test_ids = [np.flatnonzero(rows["split"] == SPLITS[name])
                                   for name in ("train", "validation", "test")]
    if any(not len(ids) for ids in (train_ids, val_ids, test_ids)):
        raise ValueError("All three episode splits are required")
    if manifest.get("token_only") and list(options.arms) != ["token"]:
        raise ValueError("Explicit-image Base features support only the token prediction head")
    targets = normalized_targets(rows, manifest["statistics"])
    pools = [train_ids[rows["label"][train_ids] == label] for label in range(4)]
    if any(not len(pool) for pool in pools):
        raise ValueError("Every class requires training samples")
    proportions = [.35, .20, .25, .20]
    natural = np.asarray([len(pool) for pool in pools])/len(train_ids)
    _, effective = balanced_batch(pools, options.batch_size, proportions, np.random.default_rng(0))
    shift = torch.tensor(np.log(natural/effective), dtype=torch.float32, device=options.device)
    output = Path(options.output).resolve()
    if lead:
        output.mkdir(parents=True, exist_ok=False)
    barrier()
    experiment = dict(arguments=vars(options), feature_fingerprint=fingerprint,
        head_selection="validation balanced_accuracy, then NLL; test evaluated after selection",
        sampling_proportions=effective.tolist(), natural_proportions=natural.tolist(),
        statistics=manifest["statistics"], scope=manifest["scope"], world_size=world, complete=False)
    if lead:
        atomic_json(output/"experiment.json", experiment)
    for arm in options.arms:
        for seed in options.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            directory = output/f"{arm}-seed{seed}"
            if lead:
                directory.mkdir()
            barrier()
            settings = dict(hidden_size=features["hidden"].shape[1], state_dim=features["states"].shape[1],
                history_steps=manifest["history_steps"], action_dim=features["history"].shape[-1],
                arm=arm, history_dropout=options.history_dropout)
            model = MotionPredictionHead(**settings).to(options.device)
            if options.classification_runs:
                if options.stage != "regression":
                    raise ValueError("Classification initialization is only for the regression stage")
                parent = Path(options.classification_runs)/f"{arm}-seed{seed}"
                previous = json.loads((parent/"metadata.json").read_text())
                if previous["feature_fingerprint"] != fingerprint or previous["stage"] != "classification":
                    raise ValueError("Classification head was trained on another cache/stage")
                model.load_state_dict(load_file(str(parent/"head.safetensors")))
            synchronize_parameters(model)
            torch.manual_seed(seed+rank*100000)
            optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=.01)
            metadata = dict(settings=settings, stage=options.stage, seed=seed, arm=arm,
                feature_fingerprint=fingerprint, logit_shift=shift.cpu().tolist(),
                parameter_count=sum(p.numel() for p in model.parameters()), world_size=world, complete=False)
            if lead:
                atomic_json(directory/"metadata.json", metadata)
            tracking = None
            if lead and options.wandb_mode != "disabled":
                import wandb
                tracking = wandb.init(project=options.wandb_project, entity=options.wandb_entity,
                    mode=options.wandb_mode, dir=str(directory), name=f"motion-probe-{options.stage}-{arm}-s{seed}",
                    config=dict(metadata, **{k: v for k, v in vars(options).items() if k != "output"}))
            best, started = None, time.monotonic()
            try:
                for step in range(1, options.steps+1):
                    model.train()
                    ids, _ = balanced_batch(pools, options.batch_size, proportions, rng)
                    ids = np.split(ids, world)[rank]
                    batch = tensor_batch(features, ids, options.device)
                    logits, regression = model(batch["hidden"], batch["states"], batch["history"], batch["history_mask"])
                    loss, parts = probe_loss(logits, regression,
                        torch.tensor(rows["label"][ids], device=options.device),
                        torch.tensor(targets[ids], device=options.device), options.stage)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite probe loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    average_gradients(model)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    if step == 1 or step % options.log_every == 0 or step == options.steps:
                        averaged = average_values([loss, parts["ce"], parts["regression"]])
                        logs = dict(step=step, loss=float(averaged[0]), ce=float(averaged[1]), regression=float(averaged[2]),
                                    elapsed_seconds=time.monotonic()-started)
                        if lead:
                            with (directory/"training.jsonl").open("a") as handle:
                                handle.write(json.dumps(logs)+"\n")
                        if tracking:
                            tracking.log({f"train/{k}": v for k, v in logs.items() if k != "step"}, step=step)
                    evaluate = step % options.eval_every == 0 or step == options.steps
                    if evaluate and lead:
                        probabilities, actual, oracle = predict(model, features, val_ids, rows, manifest["statistics"],
                            shift, options.device, options.batch_size)
                        val_rows = {key: value[val_ids] for key, value in rows.items()}
                        scores = prediction_metrics(val_rows, probabilities,
                            actual if options.stage == "regression" else None,
                            oracle if options.stage == "regression" else None, manifest["statistics"])
                        if options.stage == "classification":
                            selection = (scores["all"]["balanced_accuracy"], -scores["all"]["nll"])
                        else:
                            error = scores["regression_predicted_class"]["all"]
                            # Comparable normalized length and radians/pi error.
                            selection = (-(error["length_normalized_mae"]+error["angle_mae_degrees"]/180),
                                         scores["all"]["balanced_accuracy"])
                        if best is None or selection > best:
                            best = selection
                            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                                      str(directory/"head.safetensors"))
                            atomic_json(directory/"validation.json", dict(step=step, metrics=scores))
                            metadata["best_step"] = step
                        print(f"{arm} seed={seed} step={step}/{options.steps} "
                              f"val_balanced_accuracy={scores['all']['balanced_accuracy']:.4f}", flush=True)
                        if tracking:
                            tracking.log({f"validation/{k}": v for k, v in scores["all"].items()
                                          if isinstance(v, (int, float))}, step=step)
                    if evaluate:
                        barrier()
                if not lead:
                    barrier()
                    continue
                model.load_state_dict(load_file(str(directory/"head.safetensors")))
                for name, ids in (("validation", val_ids), ("test", test_ids)):
                    probabilities, actual, oracle = predict(model, features, ids, rows, manifest["statistics"],
                        shift, options.device, options.batch_size)
                    subset = {key: value[ids] for key, value in rows.items()}
                    metrics = prediction_metrics(subset, probabilities,
                        actual if options.stage == "regression" else None,
                        oracle if options.stage == "regression" else None, manifest["statistics"])
                    saved = dict(row_id=ids, probabilities=probabilities)
                    if options.stage == "regression":
                        saved.update(predicted_targets=actual, oracle_targets=oracle)
                    np.savez_compressed(directory/f"{name}_predictions.npz", **saved)
                    atomic_json(directory/f"{name}_metrics.json", metrics)
                    if tracking:
                        for key, value in metrics["all"].items():
                            if isinstance(value, (float, int)):
                                tracking.summary[f"{name}/{key}"] = value
                metadata["complete"] = True
                atomic_json(directory/"metadata.json", metadata)
            finally:
                if tracking:
                    tracking.finish()
            barrier()
    if not lead:
        barrier()
        return
    # Persistence is evaluated only where a full historical chunk exists.
    prior = rows["past_label"][test_ids]
    available = prior >= 0
    ids = test_ids[available]
    probabilities = np.eye(4)[prior[available]]
    baseline = prediction_metrics({key: value[ids] for key, value in rows.items()}, probabilities,
        rows["past_targets"][ids], rows["past_targets"][ids], manifest["statistics"])
    baseline["coverage"] = dict(evaluated=int(available.sum()), total=len(test_ids),
                                fraction=float(available.mean()))
    atomic_json(output/"persistence_test.json", baseline)
    experiment["complete"] = True
    atomic_json(output/"experiment.json", experiment)
    barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("classification", "regression"), default="classification")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--history-dropout", type=float, default=0.0)
    parser.add_argument("--classification-runs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="disabled")
    parser.add_argument("--wandb-project", default="OpenFlyV2")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    if args.log_every < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Invalid log interval or duplicate arms/seeds")
    args.device = initialize(args.device)
    try:
        run(args)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
