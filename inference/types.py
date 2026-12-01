"""Data contracts exchanged across the SimEnv/Policy boundary.

Everything here is plain data — no torch, no cv2 imports — so that a
remote client (HTTP / gRPC) can serialize/deserialize these without
pulling in the sim-side dependency tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class Observation:
    """One observation snapshot from the sim.

    Model-agnostic: contains raw dataset-unit poses and BGR frames only.
    Any normalization (state / action) is the policy's business.
    """

    step: int
    image: np.ndarray  # BGR ndarray, HxWx3, dtype uint8
    absolute_pose: tuple[float, float, float, float]  # (x, y, z, yaw) world / dataset units
    relative_state: np.ndarray  # (4,) body-frame delta from episode start: (dx, dy, dz, dyaw)
    instruction: str
    repo_id: str  # env name; used by policies that key normalization on it
    gt_boxes_xyxy: list[tuple[float, float, float, float]] = field(default_factory=list)
    min_distance: float = float("inf")  # to goal / building / surface
    surface_distance: Optional[float] = None
    target_boxes_info: list[dict] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyAction:
    """Action returned by a Policy for a single step."""

    delta_xyz: np.ndarray  # (3,) body-frame position delta, in dataset units
    stop: bool = False
    debug_texts: list[str] = field(default_factory=list)  # rendered as overlay in videos


@dataclass
class StepResult:
    """Return value of SimEnv.step()."""

    obs: Observation
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeSummary:
    """Per-sample rollout summary computed by SimEnv on episode end."""

    env_name: str
    sample_idx: int
    success: int  # 0/1
    distance_to_goal: float
    collision: bool
    instruction: str
    start_position: tuple[float, float, float]
    end_position: tuple[float, float, float]
    final_position: tuple[float, float, float]
    surface_distance: Optional[float]
    spl: float
    osr: int
    steps_taken: int
    trajectory_length: float
    path_length: float
    stop_error: int
    image_error: bool
    path: str
    video_path: Optional[str] = None
    collision_image_path: Optional[str] = None
    collision_screen_image_path: Optional[str] = None


@dataclass
class EnvSummary:
    """Aggregate summary across all samples of one environment."""

    env_name: str
    total_samples: int
    available_samples: int
    success_rate: float
    spl: float
    osr: float
    avg_distance_to_goal: float
    success_count: int
