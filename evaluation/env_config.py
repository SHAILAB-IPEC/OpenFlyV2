"""Per-environment yaml + PLY discovery, factored out of test_full_his."""

from __future__ import annotations

import os
from typing import Optional

import yaml


def load_pos_ratio(env_name: str, default: float = 5.0) -> float:
    """Load the scene geometry scale used for evaluation."""
    candidates = [os.path.join(os.environ.get("OPENFLY_ENV_CONFIGS_DIR", "configs/scenes"),
                               f"{env_name}.yaml")]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            ratio = cfg.get("traj_map", {}).get("pcd_scale_ratio", default)
            print(f"[env_config] {env_name}: pcd_scale_ratio={ratio} (from {path})")
            return float(ratio)

    raise FileNotFoundError(f"Missing scene scale configuration: {candidates}")


def resolve_ply_folder(env_name: str) -> str:
    candidates = [
        os.path.join("dataset", "dense_ins_data", env_name),
        os.path.join("dataset", "dense_ins_data0", env_name),
    ]
    for c in candidates:
        if os.path.isdir(c):
            if c != candidates[0]:
                print(f"[env_config] Using fallback PLY folder for {env_name}: {c}")
            return c
    raise FileNotFoundError(f"Missing point clouds for {env_name}: {candidates}")


def infer_env_kind(env_name: str) -> str:
    if "gs" in env_name:
        return "gs"
    if "airsim" in env_name:
        return "airsim"
    if "ue" in env_name:
        return "ue"
    return "unknown"
