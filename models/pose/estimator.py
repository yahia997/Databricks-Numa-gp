"""PoseEstimator: the only class other modules (Movement, main.py) should use"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import cv2
import numpy as np

from .inference import ViTPoseInference
from .postprocessing import decode_heatmaps
from .preprocessing import preprocess_image

# COCO-17 order (same as ViTPose output and SyRIP annotations)
JOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}
NUM_KEYPOINTS = len(JOINT_NAMES)  # 17
CONFIDENCE_THRESHOLD = 0.3

_VISION_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(_VISION_DIR, "weights", "pose", "vitpose_base_int8_merged.onnx")


def is_reliable(
    keypoints: np.ndarray, joint: str | int, threshold: float = CONFIDENCE_THRESHOLD
) -> bool:
    idx = JOINT_INDEX[joint] if isinstance(joint, str) else joint
    return bool(keypoints[idx, 2] >= threshold)


class PoseEstimator:
    def __init__(
        self,
        model_path: Optional[str] = None,
        intra_threads: Optional[int] = None,
        inter_threads: Optional[int] = None,
    ):
        model_path = model_path or os.getenv("POSE_MODEL_PATH") or DEFAULT_MODEL_PATH
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Pose model not found: {model_path}\n"
                "Put the .onnx in vision/weights/pose/ or set POSE_MODEL_PATH."
            )
        intra = (
            intra_threads if intra_threads is not None else int(os.getenv("ORT_INTRA_THREADS", "4"))
        )
        inter = (
            inter_threads if inter_threads is not None else int(os.getenv("ORT_INTER_THREADS", "1"))
        )
        self.model_path = model_path
        self._model = ViTPoseInference(model_path, intra, inter)

    def _predict_raw(self, frame: np.ndarray, box: Optional[Sequence[float]] = None) -> np.ndarray:
        """(17, 3): x, y in frame pixels and confidence, before any clipping."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a (H, W, 3) BGR uint8 numpy array")
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            raise ValueError("frame is empty")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = (0.0, 0.0, float(w), float(h)) if box is None else box  # default: whole frame
        boxes = [[list(box)]]
        heatmaps = self._model.predict(preprocess_image(rgb, boxes))
        if heatmaps.ndim != 4 or heatmaps.shape[1] != NUM_KEYPOINTS:
            raise RuntimeError(
                f"Unexpected model output shape {heatmaps.shape}; expected (1, {NUM_KEYPOINTS}, H, W)"
            )
        keypoints, scores = decode_heatmaps(heatmaps, boxes)

        out = np.empty((NUM_KEYPOINTS, 3), dtype=np.float32)
        out[:, :2] = keypoints[0]
        out[:, 2] = scores[0]
        return out

    def predict(self, frame: np.ndarray, box: Optional[Sequence[float]] = None) -> np.ndarray:
        """(17, 3): x, y NORMALIZED 0-1 (clipped), confidence 0-1. Joints are never dropped."""
        h, w = frame.shape[:2]
        out = self._predict_raw(frame, box)
        out[:, 0] = np.clip(out[:, 0] / w, 0.0, 1.0)
        out[:, 1] = np.clip(out[:, 1] / h, 0.0, 1.0)
        out[:, 2] = np.clip(out[:, 2], 0.0, 1.0)
        return out

    def predict_pixels(
        self, frame: np.ndarray, box: Optional[Sequence[float]] = None
    ) -> np.ndarray:
        """Same as predict() but x, y in pixels (clipped to the frame)."""
        kp = self.predict(frame, box)
        h, w = frame.shape[:2]
        kp[:, 0] *= w
        kp[:, 1] *= h
        return kp

    def predict_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp: float,
        box: Optional[Sequence[float]] = None,
    ):
        from shared.pose_schema import Keypoint, PoseFrame  # only if the team has this schema

        kp = self.predict(frame, box)
        return PoseFrame(
            frame_id=frame_id,
            timestamp=timestamp,
            keypoints=[
                Keypoint(
                    name=JOINT_NAMES[i],
                    x=float(kp[i, 0]),
                    y=float(kp[i, 1]),
                    confidence=float(kp[i, 2]),
                )
                for i in range(NUM_KEYPOINTS)
            ],
        )

    @staticmethod
    def draw(
        frame: np.ndarray, keypoints: np.ndarray, threshold: float = CONFIDENCE_THRESHOLD
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        for x, y, c in keypoints:
            if c >= threshold:
                cv2.circle(vis, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)
        return vis