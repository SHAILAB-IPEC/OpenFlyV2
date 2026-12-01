from __future__ import annotations

import base64
from typing import Optional

import cv2
import numpy as np
import requests

from inference.types import EpisodeSummary, Observation, StepResult


def _decode_image_b64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _obs_from_dict(payload: dict) -> Observation:
    return Observation(
        step=int(payload["step"]),
        image=_decode_image_b64(payload["image_b64"]),
        absolute_pose=tuple(payload["absolute_pose"]),
        relative_state=np.asarray(payload["relative_state"], dtype=np.float32),
        instruction=payload["instruction"],
        repo_id=payload["repo_id"],
        gt_boxes_xyxy=[tuple(b) for b in payload.get("gt_boxes_xyxy", [])],
        min_distance=float(payload.get("min_distance", float("inf"))),
        surface_distance=payload.get("surface_distance"),
        target_boxes_info=payload.get("target_boxes_info", []),
        extra=payload.get("extra", {}),
    )


def _encode_frame(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class SimClient:
    def __init__(
        self,
        base_url: str,
        env_name: str,
        max_steps: int = 200,
        session_id: str = "default",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.env_name = env_name
        self.repo_id = env_name
        self.session_id = session_id
        self.timeout = timeout
        self._s = requests.Session()

        resp = self._s.post(
            f"{self.base_url}/session",
            json={"env_name": env_name, "max_steps": max_steps, "session_id": session_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        info = resp.json()
        self.pos_ratio = float(info.get("pos_ratio", 1.0))

    def reset(self, sample: dict) -> Observation:
        resp = self._s.post(
            f"{self.base_url}/session/{self.session_id}/reset",
            json={"sample": sample},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return _obs_from_dict(resp.json()["observation"])

    def step(self, delta_xyz, stop: bool = False) -> StepResult:
        payload = {
            "delta_xyz": [float(v) for v in np.asarray(delta_xyz).reshape(-1)[:3]],
            "stop": bool(stop),
        }
        resp = self._s.post(
            f"{self.base_url}/session/{self.session_id}/step",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        return StepResult(
            obs=_obs_from_dict(body["observation"]),
            done=bool(body["done"]),
            info=body.get("info", {}),
        )

    def finalize_episode(
        self,
        frames: Optional[list[np.ndarray]] = None,
        output_dir: Optional[str] = None,
        sample_idx: int = -1,
        fps: int = 10,
    ) -> EpisodeSummary:
        payload = {
            "sample_idx": int(sample_idx),
            "output_dir": output_dir,
            "frames_b64": [_encode_frame(f) for f in (frames or [])],
            "fps": int(fps),
        }
        resp = self._s.post(
            f"{self.base_url}/session/{self.session_id}/finalize",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        return EpisodeSummary(**body)

    def env_summary(self, available_samples: Optional[int] = None):
        params = {}
        if available_samples is not None:
            params["available_samples"] = int(available_samples)
        resp = self._s.get(
            f"{self.base_url}/session/{self.session_id}/summary",
            params=params,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        try:
            self._s.delete(
                f"{self.base_url}/session/{self.session_id}",
                timeout=self.timeout,
            )
        except requests.RequestException:
            # The remote session may already be unreachable during error cleanup.
            pass
        finally:
            self._s.close()
