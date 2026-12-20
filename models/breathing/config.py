"""Static settings of the breathing-rate (respiration) estimator.

The values mirror `configs/inference/deepphys_deep_infer.yaml` of the AIR-400 project
(DeepPhys, infant, 96x96 input, 180-frame chunks) with ONE deliberate difference:
NO region-of-interest crop is applied (no pose / body detector) - the whole frame is used.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# Root of the `vision/` package (parent of `modules/`).
VISION_ROOT = Path(__file__).resolve().parents[2]

# ONNX Runtime performance knobs (shared with the other modules).
ORT_INTRA_THREADS = int(os.getenv("ORT_INTRA_THREADS", "4"))
ORT_INTER_THREADS = int(os.getenv("ORT_INTER_THREADS", "1"))

# Default location of the exported model: weights/respiration/DeepPhys.onnx
DEFAULT_MODEL_PATH = VISION_ROOT / "weights" / "respiration" / "deepphys" / "breath_unified.onnx"

# "deep" = OpenCV DeepFlow (what the checkpoint was trained with; needs opencv-contrib,
# ~5 frame pairs/s on CPU). "farneback" = fast (~80 pairs/s) but NOT the training flow.
SUPPORTED_FLOW_METHODS = ("deep", "farneback")


def _resolve_model_path() -> Path:
    """Use BREATHING_MODEL_PATH if set, otherwise fall back to the default path."""
    return Path(os.getenv("BREATHING_MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def _resolve_flow_method() -> str:
    return os.getenv("BREATHING_OF_METHOD", "deep").strip().lower()


def _resolve_max_frames() -> int:
    return int(os.getenv("BREATHING_MAX_FRAMES", "1800"))  # 60 s at 30 fps


@dataclass(frozen=True)
class BreathingConfig:
    """Everything the pipeline needs to know about the breathing model."""

    # Where the ONNX file lives (overridable with BREATHING_MODEL_PATH).
    model_path: Path = field(default_factory=_resolve_model_path)

    # Optical-flow method (overridable with BREATHING_OF_METHOD).
    flow_method: str = field(default_factory=_resolve_flow_method)

    # Only the first `max_frames` frames are used (BREATHING_MAX_FRAMES). Reported back.
    max_frames: int = field(default_factory=_resolve_max_frames)

    fs: int = 20

    # Frames are downsampled to this (width, height) before the flow is computed.
    prep_size: Tuple[int, int] = (320, 180)

    # Model input (width, height).
    model_size: Tuple[int, int] = (96, 96)

    # Frames per chunk; leftover frames at the end of the video are dropped.
    chunk_length: int = 180

    # Infant respiration band in Hz (18-60 breaths/min).
    infant_band_hz: Tuple[float, float] = (0.3, 1.0)

    # Smoothing strength of the detrending step.
    detrend_lambda: int = 100

    # Frames sent to the model per ONNX call when the model accepts any batch size.
    batch_frames: int = 180

    def __post_init__(self) -> None:
        if self.flow_method not in SUPPORTED_FLOW_METHODS:
            raise ValueError(
                f"Unsupported BREATHING_OF_METHOD '{self.flow_method}'. "
                f"Use one of: {', '.join(SUPPORTED_FLOW_METHODS)}"
            )
        if self.max_frames < self.chunk_length:
            raise ValueError("max_frames must be at least one chunk (chunk_length frames)")