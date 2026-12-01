"""Create simulator backends and per-scene geometry helpers."""
from typing import Any, Tuple

def make_bridge(env_name: str) -> Tuple[Any, float]:
    """Return (bridge, pos_ratio) for the given env_name.

    pos_ratio is 1.0 for airsim/ue and env-specific for gs (loaded from yaml).
    """

    from .env_bridge import AirsimBridge, GSAirsimBridge, UEBridge  # noqa: E402
    from .env_config import load_pos_ratio, infer_env_kind

    kind = infer_env_kind(env_name)
    if kind == "gs":
        return GSAirsimBridge(env_name), load_pos_ratio(env_name)
    if kind == "airsim":
        return AirsimBridge(env_name), 1.0
    if kind == "ue":
        return UEBridge(ue_ip="127.0.0.1", ue_port="9000", env_name=env_name), 1.0
    raise ValueError(f"Unknown env kind for {env_name}")


def make_helpers(env_name: str, bridge: Any, ply_folder: str):
    """Build TrajectoryProcessor / SurfaceDistanceChecker / PointCloudCollisionChecker.

    GS scenes need to pass camera intrinsics into the box processor;
    airsim/ue accept the default constructor.
    """

    from .env_bridge import (  # noqa: E402
        TrajectoryProcessor,
        SurfaceDistanceChecker,
        PointCloudCollisionChecker,
    )
    from .env_config import infer_env_kind

    if infer_env_kind(env_name) == "gs":
        box_processor = TrajectoryProcessor(
            ply_folder,
            img_width=bridge.camera_width,
            img_height=bridge.camera_height,
            fov=bridge.camera_fov,
        )
    else:
        box_processor = TrajectoryProcessor(ply_folder)

    surface = SurfaceDistanceChecker.from_trajectory_processor(box_processor)
    collision = PointCloudCollisionChecker.from_point_clouds(
        box_processor.buildings, voxel_width=0.2, dilate_radius=0.0,
    )
    return box_processor, surface, collision
