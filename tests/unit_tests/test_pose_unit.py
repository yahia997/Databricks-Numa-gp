import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

# Adjust this path if your models/ folder lives somewhere else in your repo
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
sys.path.insert(0, str(MODELS_DIR))

from pose.estimator import JOINT_NAMES, NUM_KEYPOINTS, PoseEstimator, is_reliable
from pose.postprocessing import (
    dark_unbiased_processing,
    decode_heatmaps,
    get_keypoint_predictions,
)
from pose.preprocessing import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    box_to_center_and_scale,
    decode_image_bytes,
    preprocess_image,
)


# ------------------------------------------------------------------ helpers
def make_fake_jpeg_bytes(bgr_color: tuple[int, int, int]) -> bytes:
    """Create a tiny valid in-memory JPEG with a solid BGR color."""
    img = np.full((64, 64, 3), bgr_color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------ preprocessing
def test_decode_image_bytes_color_order():
    # Pure RED in BGR is (0, 0, 255); in RGB it is (255, 0, 0).
    # This test catches the double BGR<->RGB swap bug automatically!
    jpeg = make_fake_jpeg_bytes((0, 0, 255))

    rgb = decode_image_bytes(jpeg, as_rgb=True)
    bgr = decode_image_bytes(jpeg, as_rgb=False)

    assert rgb.shape == (64, 64, 3)
    assert rgb[32, 32, 0] > 200 and rgb[32, 32, 2] < 50   # R high, B low
    assert bgr[32, 32, 2] > 200 and bgr[32, 32, 0] < 50   # B low, R high


def test_decode_image_bytes_rejects_corrupt_data():
    with pytest.raises(ValueError, match="Could not decode image bytes"):
        decode_image_bytes(b"\xff\xd8\xff\xe0fake-jpeg-frame-0")


def test_preprocess_image_handles_empty_boxes():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = preprocess_image(img, [[]])

    assert out.shape == (0, 3, MODEL_HEIGHT, MODEL_WIDTH)
    assert out.dtype == np.float32


def test_preprocess_image_valid_box_shape_and_dtype():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = [[[10, 20, 100, 200]]]

    out = preprocess_image(img, boxes)

    assert out.shape == (1, 3, MODEL_HEIGHT, MODEL_WIDTH)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"] is True


def test_box_to_center_and_scale_preserves_aspect_ratio():
    center, scale = box_to_center_and_scale([10, 20, 100, 200])

    assert np.allclose(center, [60.0, 120.0])
    ratio = scale[0] / scale[1]
    assert np.isclose(ratio, MODEL_WIDTH / MODEL_HEIGHT, atol=1e-4)


# ----------------------------------------------------------- postprocessing
def test_get_keypoint_predictions_finds_exact_peak():
    heatmaps = np.zeros((1, NUM_KEYPOINTS, 64, 48), dtype=np.float32)
    # Put a single bright peak at (x=12, y=30) for joint 0
    heatmaps[0, 0, 30, 12] = 0.95

    coords, scores = get_keypoint_predictions(heatmaps)

    assert np.allclose(coords[0, 0], [12.0, 30.0])
    assert np.isclose(scores[0, 0, 0], 0.95)


def test_dark_processing_does_not_explode_on_flat_heatmap():
    heatmaps = np.zeros((1, NUM_KEYPOINTS, 64, 48), dtype=np.float32)
    coords = np.zeros((1, NUM_KEYPOINTS, 2), dtype=np.float32)

    refined = dark_unbiased_processing(coords, heatmaps)

    assert np.all(np.isfinite(refined))
    # Refinement must never shift a peak by more than 1 heatmap cell
    assert np.all(np.abs(refined - coords) <= 1.0 + 1e-6)


def test_decode_heatmaps_rejects_mismatched_box_count():
    heatmaps = np.zeros((2, NUM_KEYPOINTS, 64, 48), dtype=np.float32)
    only_one_box = [[[0, 0, 100, 100]]]

    with pytest.raises(ValueError, match="Number of boxes must match"):
        decode_heatmaps(heatmaps, only_one_box)


# ---------------------------------------------------------------- estimator
def test_pose_estimator_clips_outputs_and_scales_pixels(tmp_path):
    # Create a tiny dummy file so os.path.isfile(model_path) passes
    fake_model = tmp_path / "dummy.onnx"
    fake_model.write_bytes(b"fake")

    # Fake heatmap output from a mocked ONNX session
    fake_heatmaps = np.zeros((1, NUM_KEYPOINTS, 64, 48), dtype=np.float32)
    fake_heatmaps[0, :, 32, 24] = 1.5  # > 1.0 to verify clipping

    mock_session = MagicMock()
    mock_session.predict.return_value = fake_heatmaps

    # Patch ViTPoseInference so we test PoseEstimator WITHOUT loading ONNX Runtime
    with patch("pose.estimator.ViTPoseInference", return_value=mock_session):
        estimator = PoseEstimator(model_path=str(fake_model))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        norm_kp = estimator.predict(frame)
        px_kp = estimator.predict_pixels(frame)

    assert norm_kp.shape == (NUM_KEYPOINTS, 3)
    assert np.all((norm_kp[:, :2] >= 0.0) & (norm_kp[:, :2] <= 1.0))
    assert np.all((norm_kp[:, 2] >= 0.0) & (norm_kp[:, 2] <= 1.0))
    # Pixel coords should be scaled back to (width=640, height=480)
    assert np.allclose(px_kp[:, 0], norm_kp[:, 0] * 640.0)
    assert np.allclose(px_kp[:, 1], norm_kp[:, 1] * 480.0)
    assert is_reliable(norm_kp, "nose", threshold=0.5) is True
    assert len(JOINT_NAMES) == 17
