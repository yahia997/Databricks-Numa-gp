"""Custom exceptions of the breathing module.

The API layer maps them to HTTP status codes:
    InvalidVideoError          -> 400 Bad Request
    ModelNotFoundError         -> 503 Service Unavailable
    FlowMethodUnavailableError -> 503 Service Unavailable
"""


class InvalidVideoError(ValueError):
    """Raised when the video cannot be opened, has no frame rate, or is too short."""


class ModelNotFoundError(FileNotFoundError):
    """Raised when the ONNX weights file does not exist at the configured path."""


class FlowMethodUnavailableError(RuntimeError):
    """Raised when the configured optical-flow method needs a missing OpenCV module."""