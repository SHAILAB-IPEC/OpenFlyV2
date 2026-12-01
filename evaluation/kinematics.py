"""Pose math shared between the SimEnv and any offline replay tooling.

Both functions here mirror the semantics baked into the training data
pipeline (see `test_full_his.py::getPoseAfterMakeAction` and
`compute_relative_state`). Do NOT change them without also changing the
data pipeline; the same body-frame convention is what the model was
trained on.
"""

from __future__ import annotations

import math

import numpy as np


def advance_pose(
    old_pose: tuple[float, float, float, float],
    delta_xyz_body: np.ndarray | list | tuple,
    yaw_ref: float,
) -> tuple[float, float, float, float]:
    """Advance `old_pose` by a body-frame position delta.

    `yaw_ref` is the yaw the body frame is currently oriented at (== the
    caller's `absolute_state[3]` in the original code). Yaw is
    re-derived from atan2(dy, dx) when there is any horizontal motion,
    exactly matching the training-time forward-kinematics.
    """

    x, y, z, yaw = old_pose
    dx = float(np.asarray(delta_xyz_body).reshape(-1)[0])
    dy = float(np.asarray(delta_xyz_body).reshape(-1)[1])
    dz = float(np.asarray(delta_xyz_body).reshape(-1)[2])

    x = x + dx * math.cos(yaw_ref) - dy * math.sin(yaw_ref)
    y = y + dx * math.sin(yaw_ref) + dy * math.cos(yaw_ref)
    z = z + dz

    if dx != 0 or dy != 0:
        if dx == 0:
            yaw = yaw_ref
        else:
            delta_yaw = math.atan2(dy, dx)
            yaw = yaw_ref + delta_yaw

    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return (float(x), float(y), float(z), float(yaw))


def body_frame_delta(
    absolute_state: tuple[float, float, float, float],
    state_zero: tuple[float, float, float, float],
    start_yaw: float,
) -> np.ndarray:
    """Return (dx_body, dy_body, dz, dyaw) relative to episode start.

    Matches `compute_relative_state` in test_full_his.py. The output is
    a (4,) float32 array in dataset units (NOT divided by pos_ratio).
    """

    tmp = np.zeros(4, dtype=np.float32)
    for i in range(4):
        tmp[i] = float(absolute_state[i]) - float(state_zero[i])
    tmp[3] = (tmp[3] + math.pi) % (2 * math.pi) - math.pi

    out = np.zeros(4, dtype=np.float32)
    out[0] = tmp[0] * math.cos(start_yaw) + tmp[1] * math.sin(start_yaw)
    out[1] = -tmp[0] * math.sin(start_yaw) + tmp[1] * math.cos(start_yaw)
    out[2] = tmp[2]
    out[3] = tmp[3]
    return out


def calculate_distance(p1, p2, dim: int = 3) -> float:
    if dim == 2:
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
    return math.sqrt(
        (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2
    )
