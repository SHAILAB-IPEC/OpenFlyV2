"""Cache one frozen prefix pass per sample; never execute the action expert."""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from .common import atomic_json, digest, extraction_shards

ROOT = Path(__file__).resolve().parents[2]
MAM_KEYS = ("mam_history_actions", "mam_history_mask", "mam_anchor_pixel_values",
            "mam_anchor_grid_thw", "mam_anchor_n", "mam_event_indices", "mam_event_mask",
            "mam_seg_start", "mam_seg_end", "mam_event_anchor_start", "mam_event_anchor_end",
            "mam_event_cache_keys", "mam_anchor_cache_keys")


@torch.inference_mode()
def extract_history_hidden(model, inputs):
    """Production prefix operations, with future actions/labels entirely excluded."""
    tokens, mask = model._make_mam_memory_prefix(
        batch_size=inputs["input_ids"].shape[0], device=inputs["input_ids"].device,
        **{key: inputs[key] for key in MAM_KEYS if key in inputs})
    prefix = model._prepend_vlm_memory_prefix(
        input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
        action_attention_mask=inputs.get("action_attention_mask"),
        memory_prefix_tokens=tokens, memory_prefix_mask=mask,
        image_grid_thw=inputs.get("image_grid_thw"), video_grid_thw=inputs.get("video_grid_thw"))
    [hidden, _], _, _ = model.qwen3_5_with_expert.forward(
        input_ids=prefix["input_ids"], inputs_embeds=prefix["inputs_embeds"],
        attention_mask=prefix["attention_mask"], position_ids=prefix["position_ids"],
        mm_token_type_ids=prefix["mm_token_type_ids"],
        **{key: inputs[key] for key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
           if key in inputs}, use_cache=False)
    result = model._history_hidden(hidden, prefix["input_ids"], prefix["attention_mask"])
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite history token features")
    return result


class IndexedRows:
    def __init__(self, dataset, local_indices, row_ids, seed):
        self.dataset, self.indices, self.row_ids, self.seed = dataset, local_indices, row_ids, seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.row_ids[index])
        random.seed(self.seed+row)
        np.random.seed((self.seed+row) % 2**32)
        torch.manual_seed(self.seed+row)
        item = self.dataset.__getitem__(int(self.indices[index]), _allow_fallback=False)
        return row, item


class ProbeCollator:
    def __init__(self, base):
        self.base = base

    def __call__(self, examples):
        ids, examples = zip(*examples)
        return torch.tensor(ids, dtype=torch.int64), self.base(examples)


def dataset_args(manifest, checkpoint_config, cache_directory):
    from training.pipeline_config import TrainPipelineConfig
    values = {}
    for field in dataclasses.fields(TrainPipelineConfig):
        if field.default is not dataclasses.MISSING:
            values[field.name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            values[field.name] = field.default_factory()
    values.update(json.loads(Path(manifest["config"]["training_config"]).read_text()))
    for key in list(values):
        if key in checkpoint_config and (key.startswith("mam_") or key in (
                "chunk_size", "history_size", "history_sampling", "use_mam_memory")):
            values[key] = checkpoint_config[key]
    values.update(train_lerobot_only=True, train_mm_only=False, pack_dataset=False,
                  reset_sample_rate=False, include_history_actions=False,
                  output_dir=str(cache_directory), action_target_config=SimpleNamespace(
                      action_normalization=checkpoint_config.get("action_normalization", "legacy_env"),
                      conditioning_normalization=checkpoint_config.get("conditioning_normalization", "legacy_dataset")))
    return SimpleNamespace(**values)


def extract(options):
    bundle = Path(options.bundle).resolve()
    manifest = json.loads((bundle/"manifest.json").read_text())
    if digest(bundle/"samples.npz") != manifest["samples_sha256"]:
        raise ValueError("Prepared samples changed")
    rows = dict(np.load(bundle/"samples.npz", allow_pickle=False))
    source = Path(manifest["config"]["checkpoint"])
    if digest(source/"config.json") != manifest["checkpoint_config_sha256"]:
        raise ValueError("Checkpoint config changed")
    if digest(manifest["config"]["training_config"]) != manifest["training_config_sha256"]:
        raise ValueError("Training preprocessing config changed")
    weights = {p.name: digest(p) for p in sorted(source.glob("*.safetensors"))}
    if not weights:
        raise ValueError("Expected a safetensors checkpoint")
    if options.num_shards < 1 or not 0 <= options.shard_index < options.num_shards:
        raise ValueError("Invalid extraction shard")
    selected_envs = list(range(len(manifest["environments"])))
    if options.environment:
        selected_envs = [i for i, env in enumerate(manifest["environments"])
                         if env["entry"]["repo_id"] == options.environment]
        if not selected_envs:
            raise ValueError("Unknown environment")
    common_identity = dict(bundle_sha256=digest(bundle/"manifest.json"), model_sha256=weights,
        processor_sha256={p.name: digest(p) for p in sorted(source.iterdir())
                          if p.is_file() and p.suffix in (".json", ".jinja")},
        feature_dtype="float16", batch_size=options.batch_size, device_type=options.device.split(":")[0],
        num_shards=options.num_shards, shard_policy="episode_sha256_v1",
        code_sha256={str(p.relative_to(ROOT)): digest(p)
                     for folder in ("data", "model", "training")
                     for p in sorted((ROOT/folder).rglob("*.py"))})
    checkpoint_config = json.loads((source/"config.json").read_text())
    # Local, unique Arrow cache avoids the shared training-output quota failure.
    if options.dataset_cache_dir:
        Path(options.dataset_cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openflyv2-motion-probe-", dir=options.dataset_cache_dir) as temporary:
        os.environ["HF_DATASETS_CACHE"] = temporary
        os.environ["DATASET_NUM_PROCESSES"] = "1"
        from transformers import AutoProcessor
        from model.aerobrain import AeroBrain
        from model.constants import DEFAULT_HISTORY_TOKEN
        from data.dataset import MultimodaLeRobotDataset, MultimodaDataCollator
        from data.schema import DataConfig, LerobotConfig
        from safetensors.torch import save_file
        args = dataset_args(manifest, checkpoint_config, temporary)
        dtype = torch.bfloat16 if options.device.startswith("cuda") else torch.float32
        model = AeroBrain.from_pretrained(source, dtype=dtype).to(options.device).eval()
        model.requires_grad_(False)
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Frozen feature extraction has trainable backbone parameters")
        args.max_action_dim = model.config.action_dim
        processor = AutoProcessor.from_pretrained(source, padding_side="right")
        if DEFAULT_HISTORY_TOKEN not in processor.tokenizer.get_vocab():
            raise ValueError("Checkpoint tokenizer is missing the history token")
        model.config.history_token_id = processor.tokenizer.convert_tokens_to_ids(DEFAULT_HISTORY_TOKEN)
        model.config.mam_prompt_token_ids = processor.tokenizer.encode(
            (model.config.mam_prompt_text or "").strip(), add_special_tokens=False)
        base_collator = ProbeCollator(MultimodaDataCollator(processor.tokenizer.pad_token_id))
        assignments = extraction_shards(rows, options.num_shards)
        readiness_written = False
        for env in selected_envs:
            ids = np.flatnonzero((rows["environment"] == env) &
                                (assignments == options.shard_index))
            if not len(ids):
                continue
            target = bundle/"features"/f"env-{env:02d}"/f"part-{options.shard_index:03d}"
            target.mkdir(parents=True, exist_ok=True)
            with (target/".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                identity = dict(common_identity, environment=env, shard_index=options.shard_index)
                path = target/"manifest.json"
                cache = json.loads(path.read_text()) if path.exists() else dict(
                    identity=identity, complete=False, rows=len(ids), shards=[])
                if cache["identity"] != identity:
                    raise ValueError("Feature lineage differs; use a new bundle")
                for shard in cache["shards"]:
                    if digest(target/shard["file"]) != shard["sha256"]:
                        raise ValueError("Corrupt cached feature shard")
                if cache["complete"]:
                    continue
                atomic_json(path, cache)
                done = sum(shard["rows"] for shard in cache["shards"])
                info = manifest["environments"][env]
                for name, checksum in info["meta_sha256"].items():
                    if digest(Path(info["root"])/"meta"/name) != checksum:
                        raise ValueError("Dataset metadata changed")
                for file, checksum in manifest["selected_parquet_sha256"].items():
                    if Path(file).is_relative_to(Path(info["root"])) and digest(file) != checksum:
                        raise ValueError("Selected episode content changed")
                selection = dict(info["entry"], episodes=np.unique(rows["episode"][ids]).tolist(), episodes_path=None)
                ds = MultimodaLeRobotDataset(args, processor,
                    data_configs=DataConfig(lerobot_datasets=[LerobotConfig(**selection)]))
                if len(ds.lerobot_dataset._datasets) != 1:
                    raise ValueError("Requested environment did not load")
                base = ds.lerobot_dataset._datasets[0]
                actual = np.asarray([int(v) for v in base.hf_dataset["index"]], dtype=np.int64)
                order = np.argsort(actual)
                positions = np.searchsorted(actual[order], rows["original_index"][ids])
                if ((positions >= len(actual)).any() or
                        not np.array_equal(actual[order][positions], rows["original_index"][ids])):
                    raise ValueError("Prepared frame IDs differ from the dataset")
                local = order[positions]
                if hasattr(model, "clear_mam_event_cache"):
                    model.clear_mam_event_cache()
                ds.cache_mam_preprocessing = True
                dataset = IndexedRows(ds, local[done:], ids[done:], manifest["config"].get("seed", 42))
                loader = torch.utils.data.DataLoader(dataset, batch_size=options.batch_size,
                    num_workers=options.workers, collate_fn=base_collator,
                    **(dict(multiprocessing_context="spawn", prefetch_factor=2) if options.workers else {}))
                hidden_size = model.hidden_size
                remaining_bytes = (len(ids)-done)*(hidden_size*2+manifest["history_steps"]*17+64)
                if shutil.disk_usage(target).free < remaining_bytes*1.2 + 128*2**20:
                    raise OSError("Insufficient space for compact feature cache")
                pending, buffered, started = [], 0, time.monotonic()
                def flush():
                    nonlocal pending, buffered, done
                    values = {key: torch.cat([record[key] for record in pending]).contiguous()
                              for key in pending[0]}
                    name = f"features-{len(cache['shards']):05d}.safetensors"
                    temporary_file = target/(name+".tmp")
                    save_file(values, str(temporary_file))
                    temporary_file.replace(target/name)
                    cache["shards"].append(dict(file=name, rows=buffered, sha256=digest(target/name)))
                    done += buffered
                    atomic_json(path, cache)
                    pending, buffered = [], 0
                for row_ids, batch in loader:
                    row_indices = row_ids.numpy()
                    if checkpoint_config.get("use_mam_memory"):
                        history = batch["mam_history_actions"][:, -manifest["history_steps"]:].float()
                        history_mask = batch["mam_history_mask"][:, -manifest["history_steps"]:].bool()
                    else:
                        # Hist4 supplies images to the prefix. The token-only head ignores this branch.
                        history = torch.from_numpy(rows["past_raw"][row_indices])
                        history_mask = torch.from_numpy(rows["past_mask"][row_indices])
                    if not np.array_equal(history_mask.numpy(), rows["past_mask"][row_indices]):
                        raise ValueError("Dataset history mask differs from strict causal window")
                    device_batch = {key: value.to(options.device) if torch.is_tensor(value) else value
                                    for key, value in batch.items()}
                    hidden = extract_history_hidden(model, device_batch).to("cpu", dtype=torch.float16)
                    record = dict(row_id=row_ids, hidden=hidden, states=batch["states"].reshape(len(row_ids), -1).float(),
                        history=history, history_mask=history_mask)
                    if any(not torch.isfinite(v).all() for v in (record["hidden"], record["states"], record["history"])):
                        raise FloatingPointError("Nonfinite cached observation")
                    if options.readiness_dir and not readiness_written:
                        ready = Path(options.readiness_dir)
                        ready.mkdir(parents=True, exist_ok=True)
                        atomic_json(ready/f"rank-{options.shard_index}.json", dict(
                            finite_features=True, rows=len(row_ids), device=options.device,
                            gpu_name=torch.cuda.get_device_name(options.device) if options.device.startswith("cuda") else None,
                            bundle_sha256=common_identity["bundle_sha256"]))
                        readiness_written = True
                    pending.append(record)
                    buffered += len(row_ids)
                    processed = len(dataset) - (len(ids)-done-buffered)
                    elapsed = time.monotonic()-started
                    rate = max(processed, 1)/max(elapsed, 1e-6)
                    print(f"env={env} rows={done+buffered}/{len(ids)} rows/s={rate:.2f} "
                          f"eta_seconds={(len(ids)-done-buffered)/rate:.0f}", flush=True)
                    if buffered >= options.shard_rows:
                        flush()
                if pending:
                    flush()
                cache["complete"] = True
                cache["hidden_size"] = hidden_size
                atomic_json(path, cache)
                del loader, ds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--environment")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--shard-rows", type=int, default=1024)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--readiness-dir", help="Write a readiness marker after the first real prefix batch")
    parser.add_argument("--dataset-cache-dir", help="Parent for a unique temporary Arrow cache; default node /tmp")
    args = parser.parse_args()
    if args.batch_size < 1 or args.shard_rows < 1 or args.workers < 0:
        parser.error("Invalid extraction batch/cache settings")
    extract(args)


if __name__ == "__main__":
    main()
