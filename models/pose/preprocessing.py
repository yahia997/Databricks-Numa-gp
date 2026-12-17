import cv2
import numpy as np


MODEL_HEIGHT = 256
MODEL_WIDTH = 192
NORMALIZE_FACTOR = 200.0
PADDING_FACTOR = 1.25

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
)

def load_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# This loads from memory directly not from disk ---------------------------------------------------
def decode_image_bytes(image_bytes: bytes, as_rgb: bool = True) -> np.ndarray:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image bytes (invalid or corrupted JPEG/PNG).")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if as_rgb else image


def box_to_center_and_scale(
    box: list | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    x, y, width, height = box[:4]

    aspect_ratio = MODEL_WIDTH / MODEL_HEIGHT

    center = np.array(
        [
            x + width * 0.5,
            y + height * 0.5,
        ],
        dtype=np.float32,
    )

    if width > aspect_ratio * height:
        height = width / aspect_ratio

    elif width < aspect_ratio * height:
        width = height * aspect_ratio

    scale = np.array(
        [
            width / NORMALIZE_FACTOR,
            height / NORMALIZE_FACTOR,
        ],
        dtype=np.float32,
    )

    scale *= PADDING_FACTOR

    return center, scale


def get_warp_matrix(
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:

    size_input = center * 2.0

    size_dst = (
        np.array(
            [
                MODEL_WIDTH,
                MODEL_HEIGHT,
            ],
            dtype=np.float32,
        )
        - 1.0
    )

    size_target = scale * NORMALIZE_FACTOR

    scale_x = size_dst[0] / size_target[0]
    scale_y = size_dst[1] / size_target[1]

    matrix = np.zeros(
        (2, 3),
        dtype=np.float32,
    )

    matrix[0, 0] = scale_x
    matrix[0, 1] = 0.0

    matrix[0, 2] = scale_x * (-0.5 * size_input[0] + 0.5 * size_target[0])

    matrix[1, 0] = 0.0
    matrix[1, 1] = scale_y

    matrix[1, 2] = scale_y * (-0.5 * size_input[1] + 0.5 * size_target[1])

    return matrix


def affine_transform(
    image: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:

    matrix = get_warp_matrix(
        center,
        scale,
    )

    transformed = cv2.warpAffine(
        image,
        matrix,
        (MODEL_WIDTH, MODEL_HEIGHT),
        flags=cv2.INTER_LINEAR,
    )

    return transformed


def normalize_image(
    image: np.ndarray,
) -> np.ndarray:

    image = image.astype(np.float32) / 255.0

    image = (image - IMAGENET_MEAN) / IMAGENET_STD

    return image


def preprocess_image(
    image: np.ndarray,
    boxes: list,
) -> np.ndarray:
    if not boxes or len(boxes[0]) == 0:
        return np.empty(
            (0, 3, MODEL_HEIGHT, MODEL_WIDTH),
            dtype=np.float32,
        )

    processed_images = []

    for box in boxes[0]:
        center, scale = box_to_center_and_scale(box)

        transformed = affine_transform(
            image,
            center,
            scale,
        )

        transformed = normalize_image(transformed)

        transformed = np.transpose(
            transformed,
            (2, 0, 1),
        )

        processed_images.append(transformed)

    batch = np.stack(
        processed_images,
        axis=0,
    )

    return np.ascontiguousarray(
        batch,
        dtype=np.float32,
    )

