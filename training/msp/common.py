"""Causal windows, fixed shape labels, and experiment provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = {"train": 0, "validation": 1, "test": 2}
ARMS = ("token", "history", "fusion", "state")
CLASS_NAMES = ("straight", "negative_turn", "negative_z_forward", "positive_turn")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def episode_split(environment, episode, seed=42):
    key = f"{seed}/{environment}/{int(episode)}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    return 0 if bucket < 80 else (1 if bucket < 90 else 2)


def extraction_shards(rows, count):
    if count < 1:
        raise ValueError("Shard count must be positive")
    pairs, inverse = np.unique(np.stack((rows["environment"], rows["episode"]), -1), axis=0,
                               return_inverse=True)
    assignments = np.asarray([int.from_bytes(hashlib.sha256(
        f"extract/{int(env)}/{int(episode)}".encode()).digest()[:8], "big") % count
        for env, episode in pairs], dtype=np.int64)
    return assignments[inverse]


def motion_geometry(actions):
    """Match analyze_motion_shapes.geometry and the navigation yaw convention.

    Input is physical step-local body deltas, NOT MIN_MAX-normalized actions.
    Heading is updated by atan2(dy, dx) unless dx is zero, as in navigation.
    """
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 3 or actions.shape[-1] != 4 or not np.isfinite(actions).all():
        raise ValueError("Expected finite actions [N,H,4]")
    xy = actions[..., :2]
    distance = np.linalg.norm(xy, axis=-1)
    yaw = np.where((distance > 1e-6) & (xy[..., 0] != 0),
                   np.arctan2(xy[..., 1], xy[..., 0]), 0.0)
    before = yaw.cumsum(axis=1) - yaw
    delta = np.stack((xy[..., 0] * np.cos(before) - xy[..., 1] * np.sin(before),
                      xy[..., 0] * np.sin(before) + xy[..., 1] * np.cos(before),
                      actions[..., 2]), axis=-1)
    path_length = np.linalg.norm(delta, axis=-1).sum(axis=1)
    shapes = delta.cumsum(axis=1) / np.maximum(path_length[:, None, None], 1e-6)
    targets = np.stack((distance.sum(axis=1), yaw.sum(axis=1)), axis=-1)
    return shapes, targets


def shape_labels(actions, centers):
    shapes, targets = motion_geometry(actions)
    centers = np.asarray(centers).reshape(4, -1)
    features = shapes.reshape(len(shapes), -1)
    if centers.shape[1] != features.shape[1] or not np.isfinite(centers).all():
        raise ValueError("Shape centers and action horizon differ")
    # Four classes; avoid materializing [N,4,H,3] for large selections.
    distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    return distances.argmin(axis=1).astype(np.int64), targets.astype(np.float32)


def causal_windows(actions, frame, horizon=12, history_steps=12):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 4 or not np.isfinite(actions).all():
        raise ValueError("Expected one finite episode [T,4]")
    if horizon < 1 or history_steps < 1 or not 0 <= frame <= len(actions) - horizon:
        raise ValueError("A complete future chunk within one episode is required")
    count = min(frame, history_steps)
    past = np.zeros((history_steps, 4), dtype=np.float32)
    mask = np.zeros(history_steps, dtype=bool)
    if count:
        past[-count:] = actions[frame-count:frame]
        mask[-count:] = True
    return past, mask, actions[frame:frame+horizon].copy()


def verify_splits(rows):
    """Reject duplicate windows, episode leakage, and illegal class labels."""
    size = len(rows["label"])
    if size == 0 or any(len(value) != size for value in rows.values()):
        raise ValueError("Empty or inconsistent sample arrays")
    if not np.isin(rows["split"], list(SPLITS.values())).all():
        raise ValueError("Unknown split")
    if not np.isin(rows["label"], np.arange(4)).all():
        raise ValueError("Unknown motion label")
    ownership, windows = {}, set()
    for env, episode, frame, split in zip(rows["environment"], rows["episode"],
                                        rows["frame"], rows["split"]):
        key = (int(env), int(episode))
        if key in ownership and ownership[key] != int(split):
            raise ValueError("The same episode occurs in different splits")
        ownership[key] = int(split)
        window = (*key, int(frame))
        if window in windows:
            raise ValueError("Duplicate action window")
        windows.add(window)


def regression_statistics(rows):
    """Per-environment physical length scale fitted on head TRAIN rows only."""
    scales = []
    for env in range(int(rows["environment"].max()) + 1):
        train = (rows["split"] == SPLITS["train"]) & (rows["environment"] == env)
        if not train.any():
            raise ValueError(f"No training samples for environment {env}")
        values = rows["targets"][train, 0]
        moving = values[values > 1e-6]
        scale = float(np.median(moving)) if len(moving) else 1.0
        scales.append(max(scale, 1e-6))
    return dict(length_scale=scales, angle_scale=float(np.pi),
                fitted_on="head_training_split_only")


def normalized_targets(rows, stats):
    scales = np.asarray(stats["length_scale"], dtype=np.float32)[rows["environment"]]
    target = rows["targets"].astype(np.float32).copy()
    target[:, 0] /= scales
    target[:, 1] /= stats["angle_scale"]
    return target


def class_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(labels), 4) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid class probabilities")
    if not len(labels):
        return dict(n=0, accuracy=None, balanced_accuracy=None, macro_f1=None,
                    recall=[None]*4, precision=[None]*4, confusion=np.zeros((4, 4), int).tolist(),
                    mean_true_class_probability=None, nll=None)
    if ((probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5)
            or not np.isin(labels, np.arange(4)).all()):
        raise ValueError("Invalid labels or probability normalization")
    prediction = probabilities.argmax(-1)
    matrix = np.bincount(labels*4+prediction, minlength=16).reshape(4, 4)
    support, predicted = matrix.sum(1), matrix.sum(0)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(4), where=support > 0)
    precision = np.divide(matrix.diagonal(), predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(4), where=precision+recall > 0)
    present = support > 0
    truth = probabilities[np.arange(len(labels)), labels]
    return dict(n=len(labels), accuracy=float((prediction == labels).mean()),
                balanced_accuracy=float(recall[present].mean()), macro_f1=float(f1[present].mean()),
                recall=[float(v) if n else None for v, n in zip(recall, support)],
                precision=precision.tolist(), class_support=support.tolist(), confusion=matrix.tolist(),
                mean_true_class_probability=float(truth.mean()),
                nll=float(-np.log(np.maximum(truth, 1e-12)).mean()))


def subset_masks(rows):
    previous, current = rows["past_label"], rows["label"]
    full = previous >= 0
    turn = np.isin(current, (1, 3))
    past_turn = np.isin(previous, (1, 3))
    return dict(all=np.ones(len(current), dtype=bool), complete_history=full,
                switching=full & (previous != current),
                entering_turn=full & ~past_turn & turn,
                exiting_turn=full & past_turn & ~turn,
                short_history=~full)


def prediction_metrics(rows, probabilities, predicted_targets=None, oracle_targets=None, stats=None):
    result = {name: class_metrics(rows["label"][mask], probabilities[mask])
              for name, mask in subset_masks(rows).items()}
    result["per_environment"] = {str(int(env)): class_metrics(
        rows["label"][rows["environment"] == env], probabilities[rows["environment"] == env])
        for env in np.unique(rows["environment"])}
    if predicted_targets is not None:
        def error_metrics(target):
            error = np.abs(np.asarray(target) - rows["targets"])
            degree_error = np.rad2deg(error[:, 1])
            scales = np.asarray(stats["length_scale"])[rows["environment"]]
            def one(mask):
                if not mask.any():
                    return dict(n=0)
                return dict(n=int(mask.sum()), length_normalized_mae=float((error[mask, 0]/scales[mask]).mean()),
                            angle_mae_degrees=float(degree_error[mask].mean()),
                            angle_within_5_degrees=float((degree_error[mask] <= 5).mean()),
                            angle_within_10_degrees=float((degree_error[mask] <= 10).mean()))
            report = {name: one(mask) for name, mask in subset_masks(rows).items()}
            report["correct_class"] = one(probabilities.argmax(-1) == rows["label"])
            report["per_environment"] = {}
            for env in np.unique(rows["environment"]):
                mask = rows["environment"] == env
                report["per_environment"][str(int(env))] = dict(
                    one(mask), length_mae_native_units=float(error[mask, 0].mean()))
            return report
        result["regression_predicted_class"] = error_metrics(predicted_targets)
        result["regression_true_class_diagnostic"] = error_metrics(oracle_targets)
    return result


def paired_episode_bootstrap(rows, correct_a, correct_b, repeats=1000, seed=42):
    """Sample EPISODES with replacement, retaining their full window clusters."""
    if not len(rows["label"]):
        return dict(n=0, difference=None, ci95=None)
    groups = np.stack((rows["environment"], rows["episode"]), axis=1)
    unique, inverse = np.unique(groups, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    difference = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    sums = np.bincount(inverse, weights=difference)
    rng = np.random.default_rng(seed)
    estimates = np.empty(repeats)
    for i in range(repeats):
        chosen = rng.integers(len(unique), size=len(unique))
        estimates[i] = sums[chosen].sum()/count[chosen].sum()
    return dict(n=len(difference), episodes=len(unique), difference=float(difference.mean()),
                ci95=np.quantile(estimates, [.025, .975]).tolist(), bootstrap_repeats=repeats)
