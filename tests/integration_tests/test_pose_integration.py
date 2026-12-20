import os
import sys
from pathlib import Path

import numpy as np
import pytest

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
sys.path.insert(0, str(MODELS_DIR))

from pose.estimator import NUM_KEYPOINTS, PoseEstimator

MODEL_PATH = os.getenv(
    "POSE_MODEL_PATH",
    "/Volumes/workspace/numa/models/vitpose_base_int8_merged.onnx",
)


@pytest.mark.skipif(
    not Path(MODEL_PATH).is_file(),
    reason=f"ONNX model not found at {MODEL_PATH} (set POSE_MODEL_PATH to run)",
)
def test_real_onnx_model_contract():
    """Verify the real ONNX file loads and returns valid (17, 3) predictions."""
    estimator = PoseEstimator(model_path=MODEL_PATH, intra_threads=2, inter_threads=1)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    keypoints = estimator.predict(frame)

    assert keypoints.shape == (NUM_KEYPOINTS, 3)
    assert keypoints.dtype == np.float32
    assert np.all(np.isfinite(keypoints))
    assert np.all((keypoints[:, :2] >= 0.0) & (keypoints[:, :2] <= 1.0))
    assert np.all((keypoints[:, 2] >= 0.0) & (keypoints[:, 2] <= 1.0))
