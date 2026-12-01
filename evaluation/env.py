"""SimEnv: model-agnostic wrapper around a single-scene drone sim.

Owns the env process (via env_bridge), the trajectory processor,
collision & surface checkers, and per-episode metric tracking. Exposes
a Gym-like `reset(sample) -> Observation` and
`step(delta_xyz, stop) -> StepResult` API.

Coordinate convention:
  - The *action* consumed by `step` is a body-frame position delta
    `(dx, dy, dz)` in DATASET UNITS. It is applied through
    `advance_pose` (same forward-kinematics used at training time).
  - The world pose is rendered by dividing by `pos_ratio` before
    calling the bridge (this scaling is a GS-scene rendering hack that
    the policy MUST NOT know about).
  - `Observation.relative_state` is the body-frame delta relative to
    episode start, in DATASET UNITS. `absolute_pose` is the raw world
    pose, also in dataset units.

Stopping:
  - The policy provides a boolean `stop`. The sim also terminates when
    `max_steps` is exhausted. Collision is only marked in info; the
    episode continues (matches the legacy behaviour).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Optional

import cv2
import numpy as np

from .bridges import make_bridge, make_helpers
from .env_config import resolve_ply_folder
from .kinematics import advance_pose, body_frame_delta, calculate_distance
from inference.types import EnvSummary, EpisodeSummary, Observation, StepResult
from .video import annotate_frame, save_desktop_screenshot, save_video_from_frames


def _compute_min_success_distance(
    end_position,
    building_position,
    new_pose,
    surface_distance: Optional[float],
) -> float:
    d_goal = calculate_distance(end_position, new_pose, dim=2)
    d_building = calculate_distance(building_position, new_pose, dim=2)
    distances = [d_goal, d_building]
    if surface_distance is not None and math.isfinite(surface_distance):
        distances.append(surface_distance)
    return float(min(distances))


def _convert_xywh_to_xyxy(boxes_xywh):
    out = []
    for x, y, w, h in boxes_xywh:
        out.append((float(x), float(y), float(x + w), float(y + h)))
    return out


class SimEnv:
    """One drone-navigation sim scene.

    Typical use:
        env = SimEnv("env_airsim_16", max_steps=200)
        for sample in samples:
            obs = env.reset(sample)
            while True:
                delta_xyz, stop, debug = policy.act(obs)
                result = env.step(delta_xyz, stop)
                obs = result.obs
                if result.done: break
            summary = env.finalize_episode(...)
        summary = env.close()
    """

    SUCCESS_DISTANCE = 25.0

    def __init__(
        self,
        env_name: str,
        max_steps: int = 200,
        boot_delay: float = 5.0,
        *,
        capture_collision_images: bool = True,
    ) -> None:
        self.capture_collision_images = capture_collision_images
        self.env_name = env_name
        self.repo_id = env_name  # alias — the model side uses this key for normalization
        self.max_steps = int(max_steps)

        print(f"[SimEnv] starting bridge for {env_name} ...")
        time.sleep(boot_delay)  # legacy behaviour before bridge instantiation

        self._ply_folder = resolve_ply_folder(env_name)
        self._bridge, self.pos_ratio = make_bridge(env_name)
        try:
            self._box_processor, self._surface_checker, self._collision_checker = make_helpers(
                env_name, self._bridge, self._ply_folder,
            )
        except Exception:
            self._bridge.stop()
            raise
        print(f"[SimEnv] {env_name}: ready (pos_ratio={self.pos_ratio}).")

        # rolling env-level metrics (mirror the legacy env_bridge.* lists)
        self.distance_to_goal: list[float] = []
        self.spl: list[float] = []
        self.success: list[int] = []
        self.osr: list[int] = []
        # `pass_len` and `traj_len` are per-episode; we track them on `self`.

        # episode state (populated by reset)
        self._active: bool = False
        self._episode_summary: Optional[EpisodeSummary] = None

    # ------------------------------------------------------------------
    # episode lifecycle
    # ------------------------------------------------------------------

    def reset(self, sample: dict) -> Observation:
        self.start_episode(sample)
        return self.observe()

    def start_episode(self, sample: dict) -> None:
        """Start a new episode from a sample dict (as loaded from EVAL_CONFIG).

        The sample dict must contain at least:
          - "path": dataset trajectory dir (has `pose_bbox_updated.json`)
          - either "gpt_instruction" or "vla_caption.result"
        Optional:
          - "high" in the path enables the -45 deg pitch.
        """

        pos_info_path = os.path.join(sample["path"], "pose_bbox_updated.json")
        with open(pos_info_path, "r", encoding="utf-8") as f:
            pose_info = json.load(f)

        target_boxes_info = pose_info["actions"][0]["bbox_info"]
        pos_list = [a["pos"] for a in pose_info["actions"]]
        yaw_list = [a["yaw"] for a in pose_info["actions"]]

        instruction = (
            sample.get("gpt_instruction")
            or sample.get("vla_caption", {}).get("result")
            or ""
        )

        start_position = pos_list[0]
        start_yaw = yaw_list[0]
        end_position = pos_list[-1]
        mid_position = (
            pose_info["aim_landmark_0"]["position"] if "aim_landmark_1" in pose_info else None
        )
        building_position = (
            pose_info["aim_landmark_1"]["position"]
            if "aim_landmark_1" in pose_info
            else pose_info["aim_landmark_0"]["position"]
        )

        pitch = -45.0 if "high" in sample["path"] else 0.0

        # place camera at episode start
        self._bridge.set_camera_pose(
            start_position[0] / self.pos_ratio,
            start_position[1] / self.pos_ratio,
            start_position[2] / self.pos_ratio,
            pitch,
            float(np.rad2deg(start_yaw)),
            0,
        )

        # episode state
        self._sample_ref = sample
        self._pose_info = pose_info
        self._target_boxes_info = target_boxes_info
        self._instruction = instruction
        self._start_position = start_position
        self._start_yaw = start_yaw
        self._end_position = end_position
        self._mid_position = mid_position
        self._building_position = building_position
        self._pitch = pitch

        self._state_zero = (
            start_position[0], start_position[1], start_position[2], start_yaw,
        )
        self._new_pose = list(self._state_zero)  # [x, y, z, yaw]
        self._absolute_state = tuple(self._state_zero)

        self._step_idx = 0
        self._flag_osr = 0
        self._pending_collision_image = None
        self._collision_happened = False
        self._collision_image_path: Optional[str] = None
        self._collision_screen_image_path: Optional[str] = None
        self._stop_error = 1  # 1 = ran out of steps / no explicit stop
        self._image_error = False
        self._pass_len = 1e-5  # matches legacy env_bridge.pass_len = 1e-5
        self._current_min_distance = float("inf")
        self._current_surface_distance: Optional[float] = None
        self._active = True
        self._episode_summary = None

        self._update_distances()

    def step(
        self,
        delta_xyz: np.ndarray | list | tuple,
        stop: bool = False,
    ) -> StepResult:
        """Advance the sim by one body-frame delta.

        Returns StepResult(obs=<next observation>, done=<episode terminated>,
        info=<per-step info incl. collision, min_distance>).
        """

        done, info = self.advance(delta_xyz, stop)
        return StepResult(obs=self.observe(), done=done, info=info)

    def advance(self, delta_xyz: np.ndarray | list | tuple, stop: bool = False) -> tuple[bool, dict]:
        """Apply an action and score its resulting pose without requesting a camera frame."""
        if not self._active:
            raise RuntimeError("SimEnv.step() called on inactive episode; call reset() first.")

        delta = np.asarray(delta_xyz, dtype=np.float32).reshape(-1)[:3]
        if not np.isfinite(delta).all():
            raise ValueError(f"non-finite action delta: {delta}")

        tmp_old_pose = list(self._new_pose)
        new_pose = advance_pose(tuple(self._new_pose), delta, self._absolute_state[3])
        self._new_pose = list(new_pose)

        self._update_distances()

        # render new pose (with pos_ratio scaling)
        self._bridge.set_camera_pose(
            new_pose[0] / self.pos_ratio,
            new_pose[1] / self.pos_ratio,
            new_pose[2] / self.pos_ratio,
            self._pitch,
            float(np.rad2deg(new_pose[3])),
            0,
        )

        # collision — point-cloud check between old and new center
        collision_this_step = False
        if self._collision_checker is not None and self._collision_checker.is_collision(
            tmp_old_pose[:3], list(new_pose[:3])
        ):
            collision_this_step = True
            if self.capture_collision_images:
                try:
                    time.sleep(5)
                    collision_image = self._bridge.get_camera_data()
                    # relative to cwd is fine here; SimEnv doesn't own an output_dir
                    self._pending_collision_image = collision_image
                except Exception:
                    self._pending_collision_image = None
            self._collision_happened = True
            self._stop_error = 1  # matches legacy: collision keeps stop_error=1

        self._pass_len += calculate_distance(tuple(tmp_old_pose), new_pose)
        self._absolute_state = tuple(new_pose)
        self._step_idx += 1

        done_stop = bool(stop) or bool(np.all(delta == 0))
        if done_stop:
            self._stop_error = 0
        done_max = self._step_idx >= self.max_steps
        done = done_stop or done_max

        # OSR counts any executed pose inside the success radius.
        if self._current_min_distance < self.SUCCESS_DISTANCE and self._flag_osr != 2:
            self._flag_osr = 2

        info = {
            "collision": collision_this_step,
            "collision_ever": self._collision_happened,
            "min_distance": self._current_min_distance,
            "surface_distance": self._current_surface_distance,
            "pass_len": self._pass_len,
            "stop_requested": bool(stop),
        }

        if done:
            self._active = False
        return done, info

    def finalize_episode(
        self,
        frames: Optional[list[np.ndarray]] = None,
        output_dir: Optional[str] = None,
        sample_idx: int = -1,
        fps: int = 10,
    ) -> EpisodeSummary:
        """Compute episode summary, save video, flush collision images.

        Frames are optional — if the caller has been rendering annotated
        frames via `render_annotated`, pass them here to encode a mp4.
        """

        # trajectory length in dataset units — mirrors env_bridge.traj_len
        if self._mid_position is not None:
            traj_len = calculate_distance(self._mid_position, self._start_position) + \
                       calculate_distance(self._end_position, self._mid_position)
        else:
            traj_len = calculate_distance(self._end_position, self._start_position)

        dis = self._current_min_distance
        if dis < self.SUCCESS_DISTANCE and not self._collision_happened:
            success = 1
            spl = min(1.0, traj_len / self._pass_len) if self._pass_len > 0 else 0.0
        else:
            success = 0
            spl = 0.0
        osr = 1 if self._flag_osr == 2 else 0

        # aggregate into rolling lists
        self.distance_to_goal.append(dis)
        self.success.append(success)
        self.spl.append(spl)
        self.osr.append(osr)

        video_path = None
        if frames and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            video_path = os.path.join(output_dir, f"{self.env_name}_{sample_idx}.mp4")
            save_video_from_frames(frames, video_path, fps=fps)

        # flush pending collision snapshots
        pending_img = getattr(self, "_pending_collision_image", None)
        if pending_img is not None and output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            self._collision_image_path = os.path.join(
                output_dir, f"{self.env_name}_{sample_idx}.png"
            )
            cv2.imwrite(self._collision_image_path, pending_img)
            screen_path = os.path.join(output_dir, f"{self.env_name}_{sample_idx}_screen.png")
            if save_desktop_screenshot(screen_path):
                self._collision_screen_image_path = screen_path
        self._pending_collision_image = None

        summary = EpisodeSummary(
            env_name=self.env_name,
            sample_idx=int(sample_idx),
            success=success,
            distance_to_goal=float(dis),
            collision=bool(self._collision_happened),
            instruction=self._instruction,
            start_position=tuple(self._start_position),
            end_position=tuple(self._end_position),
            final_position=(float(self._new_pose[0]), float(self._new_pose[1]), float(self._new_pose[2])),
            surface_distance=self._current_surface_distance,
            spl=float(spl),
            osr=int(osr),
            steps_taken=int(self._step_idx),
            trajectory_length=float(traj_len),
            path_length=float(self._pass_len),
            stop_error=int(self._stop_error),
            image_error=bool(self._image_error),
            path=self._sample_ref["path"],
            video_path=video_path,
            collision_image_path=self._collision_image_path,
            collision_screen_image_path=self._collision_screen_image_path,
        )
        self._episode_summary = summary
        return summary

    def env_summary(self, available_samples: Optional[int] = None) -> EnvSummary:
        n = len(self.success)
        return EnvSummary(
            env_name=self.env_name,
            total_samples=n,
            available_samples=int(available_samples if available_samples is not None else n),
            success_rate=(sum(self.success) / n) if n else 0.0,
            spl=(sum(self.spl) / n) if n else 0.0,
            osr=(sum(self.osr) / n) if n else 0.0,
            avg_distance_to_goal=(sum(self.distance_to_goal) / n) if n else 0.0,
            success_count=int(sum(self.success)),
        )

    def close(self) -> None:
        """Shut down the bridge + kill lingering sim processes."""

        try:
            if hasattr(self._bridge, "stop"):
                self._bridge.stop()
        except Exception as exc:
            print(f"[SimEnv] bridge.stop() failed: {exc}")
        time.sleep(5)

    # ------------------------------------------------------------------
    # observation / render helpers
    # ------------------------------------------------------------------

    def _update_distances(self) -> None:
        # distance metrics
        target_id = self._target_boxes_info[-1]["id"]
        surface_distance = self._surface_checker.distance_to_surface(self._new_pose[:3], target_id)
        min_dist = _compute_min_success_distance(
            self._end_position, self._building_position, self._new_pose, surface_distance,
        )
        self._current_surface_distance = surface_distance
        self._current_min_distance = min_dist

    def observe(self) -> Observation:
        """Capture a fresh observation at the current pose."""

        raw_image = self._bridge.get_camera_data()
        image = raw_image.copy() if isinstance(raw_image, np.ndarray) else np.array(raw_image)

        # GT boxes in xywh -> xyxy, in normalized [0,1] coords
        gt_boxes_xywh = []
        for tbi in self._target_boxes_info:
            box = self._box_processor.get_bbox(
                self._new_pose[:3], self._new_pose[3], [tbi["id"]]
            )
            if box[2] > 0 and box[3] > 0:
                gt_boxes_xywh.append(box)
        gt_boxes_xyxy = _convert_xywh_to_xyxy(gt_boxes_xywh)

        # body-frame relative state (delta from episode start)
        rel_state = body_frame_delta(self._absolute_state, self._state_zero, self._start_yaw)

        obs = Observation(
            step=self._step_idx,
            image=image,
            absolute_pose=tuple(self._new_pose),
            relative_state=rel_state,
            instruction=self._instruction,
            repo_id=self.repo_id,
            gt_boxes_xyxy=gt_boxes_xyxy,
            min_distance=float(self._current_min_distance),
            surface_distance=self._current_surface_distance,
            target_boxes_info=list(self._target_boxes_info),
        )
        return obs

    def render_annotated(
        self,
        obs: Observation,
        extra_texts: list[str] | None = None,
        include_default_overlay: bool = True,
    ) -> np.ndarray:
        """Return an annotated BGR frame ready to be pushed to a video buffer.

        `extra_texts` is where a policy passes model-side info (e.g.
        the raw + normalized action strings). The default overlay adds
        idx / step / state / min-distance so videos remain informative
        even for policies that don't provide any debug text.
        """

        texts: list[str] = []
        if include_default_overlay:
            state = obs.relative_state.reshape(-1)
            texts += [
                f"Step: {obs.step}",
                f"State: [{', '.join(f'{v:.2f}' for v in state)}]",
                f"Min Distance: {obs.min_distance:.2f}",
            ]
        if extra_texts:
            texts += list(extra_texts)
        return annotate_frame(obs.image, texts, obs.gt_boxes_xyxy, None)
