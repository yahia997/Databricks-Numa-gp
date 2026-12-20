"""Inference: wraps the ONNX Runtime session of the DeepPhys model.

Contract (exported from the PyTorch checkpoint):
    input : float32 (N, 6, 96, 96)   channels 0-2 = flow (dx, dy, magnitude), 3-5 = RGB frame
    output: float32 (N, 1)           one respiration-derivative value per frame
DeepPhys treats frames independently, so any batching gives the same result. The batch
axis may be dynamic or fixed at export time; both are handled.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from vision.modules.breathing.config import ORT_INTER_THREADS, ORT_INTRA_THREADS
from vision.modules.breathing.exceptions import ModelNotFoundError


class BreathingModel:
    """Loads the ONNX file once (lazily) and runs the forward pass."""

    def __init__(self, model_path: Path, batch_frames: int = 180):
        self.model_path = Path(model_path)
        self.batch_frames = batch_frames
        self._session: ort.InferenceSession | None = None
        self._input_name = ""
        self._output_name = ""
        self._fixed_batch: int | None = None

    def load(self) -> None:
        """Create the ONNX Runtime session (CPU). Safe to call repeatedly."""
        if self._session is not None:
            return
        if not self.model_path.is_file():
            raise ModelNotFoundError(f"Model weights not found at: {self.model_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = ORT_INTRA_THREADS
        options.inter_op_num_threads = ORT_INTER_THREADS
        session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        model_input = session.get_inputs()[0]
        batch_dim = model_input.shape[0]
        self._fixed_batch = batch_dim if isinstance(batch_dim, int) else None
        self._input_name = model_input.name
        self._output_name = session.get_outputs()[0].name
        self._session = session

    def _run(self, batch: np.ndarray) -> np.ndarray:
        assert self._session is not None
        return self._session.run([self._output_name], {self._input_name: batch})[0]

    def predict(self, frames: np.ndarray) -> np.ndarray:
        """Run (M, 6, H, W) frames through the model and return (M,) float32 values."""
        self.load()
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        step = self._fixed_batch or self.batch_frames
        outputs = []
        for start in range(0, frames.shape[0], step):
            part = frames[start : start + step]
            real = part.shape[0]
            if self._fixed_batch and real < self._fixed_batch:  # pad the last slice
                pad = np.repeat(part[-1:], self._fixed_batch - real, axis=0)
                part = np.concatenate([part, pad], axis=0)
            outputs.append(self._run(part).reshape(part.shape[0], -1)[:real, 0])
        return np.concatenate(outputs).astype(np.float32)