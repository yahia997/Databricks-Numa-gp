"""Preprocessing: video file -> model-ready chunks (no pose / no ROI crop).

Follows the AIR-400 `PreProcessor` step by step for the config used by the DeepPhys
checkpoint, minus the infant-region crop:

    1. decode (RGB), resize to 320x180 (INTER_AREA)
    2. grayscale -> dense optical flow between consecutive frames (dx, dy, magnitude);
       the last frame gets a zero flow
    3. z-score standardise frames and flow with statistics of the WHOLE clip
    4. resize to 96x96 (flow is rescaled by 96/width and 96/height, magnitude recomputed)
    5. pack [flow(3) | frame(3)] -> 6 channels, cut into 180-frame chunks (remainder dropped)

Memory: the original keeps every full-size frame and flow in RAM. Resizing and
standardising are both linear, so resize(standardise(x)) == standardise(resize(x)) when the
statistics come from the full-size data. This module therefore accumulates the statistics
while streaming and keeps only the 96x96 data (about 30x less memory), with the same result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Tuple

import cv2
import numpy as np

from vision.modules.breathing.config import BreathingConfig
from vision.modules.breathing.exceptions import FlowMethodUnavailableError, InvalidVideoError

FlowFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

# Same weights as torchvision's RGB -> grayscale used by the original code.
_GRAY_WEIGHTS = (0.2989, 0.587, 0.114)


@dataclass
class PreprocessedVideo:
    """Result of preprocessing one video."""

    clips: np.ndarray  # (n_chunks, chunk_length, 6, H, W) float32
    fs: int  # frames per second
    frames_used: int  # frames read (before dropping the remainder)


class BreathingPreprocessor:
    """Turns a video file into the clips the DeepPhys ONNX model expects."""

    def __init__(self, config: BreathingConfig):
        self.config = config

    # ------------------------------------------------------------------ helpers
    def _flow_fn(self) -> FlowFn:
        """Return a function (prev_gray, gray) -> (H, W, 2) float32 flow."""
        if self.config.flow_method == "farneback":
            params = (0.5, 3, 15, 3, 5, 1.2, 0)  # same defaults as the original code

            def farneback(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
                return cv2.calcOpticalFlowFarneback(prev, curr, None, *params)

            return farneback

        if not hasattr(cv2, "optflow"):
            raise FlowMethodUnavailableError(
                "OF method 'deep' needs cv2.optflow (opencv-contrib-python-headless). "
                "Install it (and remove opencv-python-headless), or set BREATHING_OF_METHOD=farneback."
            )
        deepflow = cv2.optflow.createOptFlow_DeepFlow()

        def deep(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
            # OpenCV's type stubs forbid None for the output flow, the runtime accepts it
            return deepflow.calc(prev, curr, None)  # type: ignore[call-overload]

        return deep

    @staticmethod
    def _open(video_path: str | Path) -> Tuple[cv2.VideoCapture, int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise InvalidVideoError("File is not a readable video.")
        fs = int(round(cap.get(cv2.CAP_PROP_FPS)))
        if fs <= 0:
            cap.release()
            raise InvalidVideoError("Video has no valid frame rate.")
        return cap, fs

    def probe(self, video_path: str | Path) -> int:
        """Cheap check that the file is a video; returns its frame rate."""
        cap, fs = self._open(video_path)
        cap.release()
        return fs

    # --------------------------------------------------------------------- main
    @staticmethod
    def _read_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
        """Yield the frames of an open video as RGB uint8 arrays."""
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __call__(self, video_path: str | Path) -> PreprocessedVideo:
        """Split a video FILE into frames and preprocess them."""
        cap, fs = self._open(video_path)
        try:
            return self.from_frames(self._read_frames(cap), fs)
        finally:
            cap.release()

    def from_frames(self, frames: Iterable[np.ndarray], fs: int) -> PreprocessedVideo:
        """Preprocess frames from ANY source (file, Kafka consumer, shared memory...).

        `frames` is an iterable of RGB uint8 arrays (height, width, 3) in time order and
        `fs` their frame rate. At most `max_frames` are consumed.
        """
        cfg = self.config
        prep_w, prep_h = cfg.prep_size
        mod_w, mod_h = cfg.model_size
        flow_fn = self._flow_fn()

        frames_small: list[np.ndarray] = []  # raw 96x96x3 float32, standardised later
        flows_small: list[np.ndarray] = []  # raw 96x96x2 float32 (dx, dy)
        f_sum = np.zeros(3, dtype=np.float64)
        f_sq = np.zeros(3, dtype=np.float64)
        fl_sum = np.zeros(2, dtype=np.float64)
        fl_sq = np.zeros(2, dtype=np.float64)
        prev_gray: np.ndarray | None = None

        for rgb in frames:
            if len(frames_small) >= cfg.max_frames:
                break
            # resize on uint8 first (like the original), then work in float32
            small = cv2.resize(rgb, (prep_w, prep_h), interpolation=cv2.INTER_AREA)
            small = small.astype(np.float32)

            gray = (
                small[..., 0] * _GRAY_WEIGHTS[0]
                + small[..., 1] * _GRAY_WEIGHTS[1]
                + small[..., 2] * _GRAY_WEIGHTS[2]
            ).astype(np.uint8)

            small64 = small.astype(np.float64)
            f_sum += small64.sum(axis=(0, 1))
            f_sq += (small64**2).sum(axis=(0, 1))
            frames_small.append(cv2.resize(small, (mod_w, mod_h), interpolation=cv2.INTER_AREA))

            if prev_gray is not None:
                flow = flow_fn(prev_gray, gray).astype(np.float32)  # (prep_h, prep_w, 2)
                dx = np.ascontiguousarray(flow[..., 0])
                dy = np.ascontiguousarray(flow[..., 1])
                fl_sum += (dx.sum(dtype=np.float64), dy.sum(dtype=np.float64))
                fl_sq += ((dx.astype(np.float64) ** 2).sum(), (dy.astype(np.float64) ** 2).sum())
                flows_small.append(
                    np.stack(
                        [
                            cv2.resize(dx, (mod_w, mod_h), interpolation=cv2.INTER_AREA),
                            cv2.resize(dy, (mod_w, mod_h), interpolation=cv2.INTER_AREA),
                        ],
                        axis=-1,
                    )
                )
            prev_gray = gray

        total = len(frames_small)
        if total < cfg.chunk_length:
            raise InvalidVideoError(
                f"Video too short: need at least {cfg.chunk_length} frames "
                f"({cfg.chunk_length / fs:.1f} s at {fs} fps), got {total}."
            )
        flows_small.append(
            np.zeros((mod_h, mod_w, 2), dtype=np.float32)
        )  # zero flow for last frame

        # whole-clip statistics (population std, like np.std); the zero-flow frame counts too
        n = float(total * prep_h * prep_w)
        f_mean = f_sum / n
        f_std = np.sqrt(np.maximum(f_sq / n - f_mean**2, 0.0))
        f_std = np.where(f_std < 1e-7, 1.0, f_std)
        fl_mean = fl_sum / n
        fl_std = np.sqrt(np.maximum(fl_sq / n - fl_mean**2, 0.0))
        fl_std = np.where(fl_std < 1e-7, 1.0, fl_std)

        n_chunks = total // cfg.chunk_length
        used = n_chunks * cfg.chunk_length  # remainder frames are dropped
        frames = (np.stack(frames_small[:used]) - f_mean.astype(np.float32)) / f_std.astype(
            np.float32
        )
        raw_flow = np.stack(flows_small[:used])
        # the original rescales the (already standardised) flow by 96/width, 96/height
        dx = (raw_flow[..., 0] - fl_mean[0]) / fl_std[0] * (mod_w / prep_w)
        dy = (raw_flow[..., 1] - fl_mean[1]) / fl_std[1] * (mod_h / prep_h)
        mag = np.sqrt(dx**2 + dy**2 + 1e-6)
        packed = np.concatenate([np.stack([dx, dy, mag], axis=-1), frames], axis=-1)  # (T, H, W, 6)
        packed = np.nan_to_num(packed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        clips = packed.reshape(n_chunks, cfg.chunk_length, mod_h, mod_w, 6).transpose(0, 1, 4, 2, 3)
        return PreprocessedVideo(clips=np.ascontiguousarray(clips), fs=fs, frames_used=total)