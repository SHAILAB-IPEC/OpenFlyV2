"""Frame annotation + video encoding helpers, factored out of test_full_his."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Iterable, Optional

import cv2
import numpy as np


def _scale_box_to_image(box_xyxy, img_shape):
    x1, y1, x2, y2 = box_xyxy
    h, w = img_shape[:2]
    return (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))


def annotate_frame(
    raw_image: np.ndarray,
    texts: Iterable[str] = (),
    gt_boxes_xyxy: Optional[list] = None,
    pred_box_xyxy: Optional[tuple] = None,
) -> np.ndarray:
    """Draw a semi-transparent info panel + optional GT/pred boxes.

    All boxes are in normalized [0,1] xyxy coords.
    """

    annotated = np.array(raw_image, copy=True, order="C")
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
    annotated = np.ascontiguousarray(annotated)

    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (500, 250), (0, 0, 0), -1)
    annotated = cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0)

    y = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text in texts:
        cv2.putText(annotated, text, (20, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 25

    img_shape = annotated.shape
    if gt_boxes_xyxy:
        boxes = gt_boxes_xyxy
        if len(boxes) == 4 and not isinstance(boxes[0], (list, tuple, np.ndarray)):
            boxes = [boxes]
        for box in boxes:
            x1, y1_, x2, y2_ = _scale_box_to_image(box, img_shape)
            if x2 > x1 and y2_ > y1_:
                cv2.rectangle(annotated, (x1, y1_), (x2, y2_), (0, 0, 255), 2)
    if pred_box_xyxy is not None:
        x1, y1_, x2, y2_ = _scale_box_to_image(pred_box_xyxy, img_shape)
        cv2.rectangle(annotated, (x1, y1_), (x2, y2_), (0, 255, 0), 2)
    return annotated


def _pad_even(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    pad_b, pad_r = h % 2, w % 2
    if pad_b == 0 and pad_r == 0:
        return frame
    return cv2.copyMakeBorder(frame, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)


def save_video_from_frames(frames: list[np.ndarray], video_path: str, fps: int = 10) -> None:
    if not frames:
        return
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    tmp_dir = tempfile.mkdtemp(prefix=f"{video_name}_frames_")
    try:
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(tmp_dir, f"{i:06d}.png"), _pad_even(frame))
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", os.path.join(tmp_dir, "%06d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-r", str(fps), video_path,
        ]
        subprocess.run(cmd, check=True)
        print(f"Video saved: {video_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def save_desktop_screenshot(save_path: str) -> bool:
    try:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)

        def _run(cmd) -> bool:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return r.returncode == 0 and os.path.exists(save_path) and os.path.getsize(save_path) > 0

        for tool, cmd in [
            ("gnome-screenshot", ["gnome-screenshot", "-f", save_path]),
            ("scrot", ["scrot", save_path]),
            ("import", ["import", "-window", "root", save_path]),
        ]:
            if shutil.which(tool) and _run(cmd):
                return True
        if shutil.which("ffmpeg") and os.environ.get("DISPLAY"):
            if _run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "x11grab", "-i", os.environ["DISPLAY"],
                "-frames:v", "1", save_path,
            ]):
                return True
        return False
    except Exception:
        return False
