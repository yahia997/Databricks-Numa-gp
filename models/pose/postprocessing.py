import cv2
import numpy as np

from .preprocessing import NORMALIZE_FACTOR, box_to_center_and_scale

DARK_KERNEL = 11
DARK_SIGMA = 0.8


def get_keypoint_predictions(
    heatmaps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    if not isinstance(
        heatmaps,
        np.ndarray,
    ):
        raise TypeError("Heatmaps should be np.ndarray")

    if heatmaps.ndim != 4:
        raise ValueError("Heatmaps should be 4-dimensional")

    batch_size, num_keypoints, _, width = heatmaps.shape

    heatmaps_reshaped = heatmaps.reshape(
        batch_size,
        num_keypoints,
        -1,
    )

    indices = np.argmax(
        heatmaps_reshaped,
        axis=2,
    ).reshape(
        batch_size,
        num_keypoints,
        1,
    )

    scores = np.amax(
        heatmaps_reshaped,
        axis=2,
    ).reshape(
        batch_size,
        num_keypoints,
        1,
    )

    coords = np.tile(
        indices,
        (1, 1, 2),
    ).astype(np.float32)

    coords[:, :, 0] = coords[:, :, 0] % width

    coords[:, :, 1] = coords[:, :, 1] // width

    return coords, scores


def gaussian_blur(
    heatmaps: np.ndarray,
) -> np.ndarray:

    blurred = np.empty_like(
        heatmaps,
        dtype=np.float32,
    )

    for batch_index in range(heatmaps.shape[0]):
        for keypoint_index in range(heatmaps.shape[1]):
            blurred[batch_index, keypoint_index] = cv2.GaussianBlur(
                heatmaps[batch_index, keypoint_index],
                (
                    DARK_KERNEL,
                    DARK_KERNEL,
                ),
                DARK_SIGMA,
                borderType=cv2.BORDER_REPLICATE,
            )

    return blurred


def dark_unbiased_processing(
    coords: np.ndarray,
    heatmaps: np.ndarray,
) -> np.ndarray:

    batch_size, num_keypoints, height, width = heatmaps.shape

    blurred = gaussian_blur(heatmaps)

    blurred = np.clip(
        blurred,
        0.001,
        50.0,
    )

    blurred = np.log(blurred)

    padded = np.pad(
        blurred,
        (
            (0, 0),
            (0, 0),
            (1, 1),
            (1, 1),
        ),
        mode="edge",
    )

    padded_width = width + 2
    padded_height = height + 2

    index = coords[:, :, 0] + 1 + (coords[:, :, 1] + 1) * padded_width

    index += (
        padded_width
        * padded_height
        * np.arange(batch_size * num_keypoints).reshape(
            -1,
            num_keypoints,
        )
    )

    index = index.astype(np.int64).reshape(
        -1,
        1,
    )

    flat = padded.flatten()

    center = flat[index]

    x_plus = flat[index + 1]

    y_plus = flat[index + padded_width]

    xy_plus = flat[index + padded_width + 1]

    xy_minus = flat[index - padded_width - 1]

    x_minus = flat[index - 1]

    y_minus = flat[index - padded_width]

    dx = 0.5 * (x_plus - x_minus)

    dy = 0.5 * (y_plus - y_minus)

    derivative = np.concatenate(
        [
            dx,
            dy,
        ],
        axis=1,
    )

    derivative = derivative.reshape(
        batch_size,
        num_keypoints,
        2,
        1,
    )

    dxx = x_plus - 2 * center + x_minus

    dyy = y_plus - 2 * center + y_minus

    dxy = 0.5 * (xy_plus - x_plus - y_plus + center + center - x_minus - y_minus + xy_minus)

    hessian = np.concatenate(
        [
            dxx,
            dxy,
            dxy,
            dyy,
        ],
        axis=1,
    )

    hessian = hessian.reshape(
        batch_size,
        num_keypoints,
        2,
        2,
    )

    eye = np.eye(
        2,
        dtype=np.float32,
    )

    hessian = np.linalg.inv(hessian + np.finfo(np.float32).eps * eye)

    offset = np.einsum(
        "ijmn,ijnk->ijmk",
        hessian,
        derivative,
    ).reshape(
        batch_size,
        num_keypoints,
        2,
    )

    # Near-singular Hessians (flat / empty heatmaps) must not throw a joint
    # far away: a refinement never moves a peak by more than 1 heatmap cell.
    offset = np.clip(offset, -1.0, 1.0)

    return coords - offset


def transform_preds(
    coords: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray:

    scale = scale * NORMALIZE_FACTOR

    output_height = output_size[0]
    output_width = output_size[1]

    scale_y = scale[1] / (output_height - 1.0)

    scale_x = scale[0] / (output_width - 1.0)

    result = np.ones_like(coords)

    result[:, 0] = coords[:, 0] * scale_x + center[0] - scale[0] * 0.5

    result[:, 1] = coords[:, 1] * scale_y + center[1] - scale[1] * 0.5

    return result


def decode_heatmaps(
    heatmaps: np.ndarray,
    boxes: list,
) -> tuple[np.ndarray, np.ndarray]:

    batch_size, _, height, width = heatmaps.shape

    flattened_boxes = [box for image_boxes in boxes for box in image_boxes]

    if len(flattened_boxes) != batch_size:
        raise ValueError("Number of boxes must match heatmap batch size")

    centers = np.zeros(
        (batch_size, 2),
        dtype=np.float32,
    )

    scales = np.zeros(
        (batch_size, 2),
        dtype=np.float32,
    )

    for i, box in enumerate(flattened_boxes):
        center, scale = box_to_center_and_scale(box)

        centers[i] = center
        scales[i] = scale

    coords, scores = get_keypoint_predictions(heatmaps)

    coords = dark_unbiased_processing(
        coords,
        heatmaps,
    )

    predictions = np.zeros_like(
        coords,
        dtype=np.float32,
    )

    for i in range(batch_size):
        predictions[i] = transform_preds(
            coords[i],
            centers[i],
            scales[i],
            (height, width),
        )

    return (
        predictions,
        scores.squeeze(-1),
    )