"""Select causal windows after a deterministic 80/10/10 episode split."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import (SPLITS, atomic_json, causal_windows, digest, episode_split,
                     regression_statistics, shape_labels, verify_splits)


def prepare(config_path, output):
    import pyarrow.parquet as pq
    import yaml

    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = json.loads(config_path.read_text())
    horizon, history_steps = config.get("horizon", 12), config.get("history_steps", 12)
    if horizon != 12 or history_steps < 1:
        raise ValueError("Existing fixed four-class centers require horizon=12")
    seed = config.get("seed", 42)
    model_config_path = Path(config["checkpoint"])/"config.json"
    checkpoint = json.loads(model_config_path.read_text())
    if checkpoint["chunk_size"] != horizon or not (checkpoint.get("use_mam_memory") or checkpoint.get("history_size", 0) > 0):
        raise ValueError("Expected a navigation checkpoint with MAM or explicit history with matching horizon")
    if checkpoint.get("use_mam_memory") and checkpoint.get("mam_history_steps", 0) < history_steps:
        raise ValueError("Explicit action history exceeds the checkpoint's MAM window")
    centers = np.load(config["components"], allow_pickle=False)["shape_centers"].reshape(4, horizon*3)
    data = yaml.safe_load(Path(config["data_config"]).read_text())
    environments = data["lerobot_datasets"]
    if len({entry["repo_id"] for entry in environments}) != len(environments):
        raise ValueError("Duplicate environment names")
    episodes_by_split = defaultdict(list)
    env_metadata = []
    for env, entry in enumerate(environments):
        root = Path(entry["root"])/entry["repo_id"]
        info = json.loads((root/"meta/info.json").read_text())
        records = [json.loads(line) for line in (root/"meta/episodes.jsonl").read_text().splitlines() if line]
        permitted = entry.get("episodes")
        if entry.get("episodes_path"):
            permitted = json.loads(Path(entry["episodes_path"]).read_text())
        permitted = None if permitted is None else set(permitted)
        for ep in sorted(records, key=lambda r: r["episode_index"]):
            episode, length = int(ep["episode_index"]), int(ep["length"])
            if (permitted is not None and episode not in permitted) or length < horizon:
                continue
            split = episode_split(entry["repo_id"], episode, seed)
            file = root/info["data_path"].format(episode_index=episode,
                episode_chunk=episode//info.get("chunks_size", 1000))
            episodes_by_split[split].append(dict(environment=env, episode=episode, length=length,
                                                 file=str(file), windows=length-horizon+1))
        if not any((root/"meta"/name).is_file() for name in ("stats.json", "episodes_stats.jsonl")):
            raise ValueError(f"No LeRobot normalization metadata under {root}")
        env_metadata.append(dict(entry=entry, root=str(root.resolve()),
            meta_sha256={path.name: digest(path) for path in sorted((root/"meta").iterdir())
                         if path.is_file() and path.suffix in (".json", ".jsonl")}))
    rng = np.random.default_rng(seed)
    selected = defaultdict(list)
    sizes = config.get("sample_sizes", {"train": 100000, "validation": 10000, "test": 20000})
    for name, split in SPLITS.items():
        if int(sizes[name]) <= 0 or not episodes_by_split[split]:
            raise ValueError(f"No eligible windows or invalid sample size for {name}")
        episodes = episodes_by_split[split]
        ends = np.cumsum([ep["windows"] for ep in episodes])
        chosen = rng.choice(int(ends[-1]), min(int(sizes[name]), int(ends[-1])), replace=False)
        positions = np.searchsorted(ends, chosen, side="right")
        for window, position in zip(chosen, positions):
            ep = episodes[position]
            frame = int(window-(ends[position-1] if position else 0))
            selected[(ep["environment"], ep["episode"], ep["file"], ep["length"])].append((frame, split))
    records, files = [], {}
    for (env, episode, file, expected), windows in sorted(selected.items()):
        table = pq.read_table(file, columns=["actions", "index", "episode_index"], use_threads=False)
        actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        indexes = np.asarray(table["index"], dtype=np.int64)
        if len(actions) != expected or not np.all(np.asarray(table["episode_index"]) == episode):
            raise ValueError(f"Episode identity/length differs from metadata: {file}")
        files[file] = digest(file)
        for frame, split in sorted(windows):
            past, mask, future = causal_windows(actions, frame, horizon, history_steps)
            label, target = shape_labels(future[None], centers)
            prior_label, prior_target = -1, np.zeros(2, np.float32)
            if frame >= horizon:
                prior_label_array, prior_target_array = shape_labels(actions[None, frame-horizon:frame], centers)
                prior_label, prior_target = int(prior_label_array[0]), prior_target_array[0]
            records.append(dict(environment=env, episode=episode, frame=frame, split=split,
                original_index=int(indexes[frame]), label=int(label[0]), targets=target[0],
                past_raw=past, past_mask=mask, past_label=prior_label, past_targets=prior_target))
    integer = ("environment", "episode", "frame", "split", "original_index", "label", "past_label")
    arrays = {key: np.asarray([record[key] for record in records],
               dtype=np.int64 if key in integer else (bool if key == "past_mask" else np.float32))
              for key in records[0]}
    verify_splits(arrays)
    statistics = regression_statistics(arrays)
    manifest = dict(version=1, token_only=not checkpoint.get("use_mam_memory"), config=config, config_sha256=digest(config_path),
        checkpoint_config_sha256=digest(model_config_path), components_sha256=digest(config["components"]),
        training_config_sha256=digest(config["training_config"]), data_config_sha256=digest(config["data_config"]),
        environments=env_metadata, selected_parquet_sha256=files, statistics=statistics,
        horizon=horizon, history_steps=history_steps,
        scope="Frozen checkpoint and pre-existing fixed classes; episode-held-out head prediction, not navigation SR",
        splits={name: dict(rows=int((arrays["split"] == value).sum()),
            class_counts=np.bincount(arrays["label"][arrays["split"] == value], minlength=4).tolist())
            for name, value in SPLITS.items()})
    if any(count == 0 for count in manifest["splits"]["train"]["class_counts"]):
        raise ValueError("Training sample lacks a class; increase sample sizes")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"samples.npz", **arrays)
    manifest["samples_sha256"] = digest(output/"samples.npz")
    atomic_json(output/"manifest.json", manifest)
    print(json.dumps(manifest["splits"], indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.config, args.output)


if __name__ == "__main__":
    main()
