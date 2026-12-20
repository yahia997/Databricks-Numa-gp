"""End-to-end pipeline: video file -> preprocessing -> ONNX model -> postprocessing."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

from vision.modules.breathing.config import BreathingConfig
from vision.modules.breathing.model import BreathingModel
from vision.modules.breathing.postprocessing import BreathingPostprocessor
from vision.modules.breathing.preprocessing import BreathingPreprocessor, PreprocessedVideo


class BreathingPipeline:
    """Single entry point used by the API. Keeps the routes free of ML logic."""

    def __init__(self, config: Optional[BreathingConfig] = None):
        self.config = config or BreathingConfig()
        self.preprocessor = BreathingPreprocessor(self.config)
        self.model = BreathingModel(self.config.model_path, self.config.batch_frames)
        self.postprocessor = BreathingPostprocessor(
            self.config.infant_band_hz, self.config.detrend_lambda
        )

    def predict_video(self, video_path: str | Path, include_waveform: bool = False) -> Dict:
        """Estimate the breathing rate of one video file.

        Raises:
            InvalidVideoError: unreadable, no frame rate, or shorter than one chunk (API -> 400)
            ModelNotFoundError: weights missing                                     (API -> 503)
            FlowMethodUnavailableError: needed OpenCV module missing                (API -> 503)
        """
        self.preprocessor.probe(video_path)  # cheap: bad file -> 400 before anything heavy
        self.model.load()  # missing weights -> 503 before the slow optical flow

        prepared = self.preprocessor(video_path)
        return self._finish(prepared, include_waveform)

    def predict_frames(
        self, frames: Iterable[np.ndarray], fs: int = 20, include_waveform: bool = False
    ) -> Dict:
        """Same as `predict_video`, for frames that already come from another source.

        `frames`: RGB uint8 arrays (height, width, 3) in time order; `fs`: frame rate.
        This is the seam for a Kafka consumer or shared memory reader.
        """
        self.model.load()
        return self._finish(self.preprocessor.from_frames(frames, fs), include_waveform)

    def _finish(self, prepared: PreprocessedVideo, include_waveform: bool) -> Dict:
        n_chunks, chunk_len = prepared.clips.shape[:2]
        frames = prepared.clips.reshape(n_chunks * chunk_len, *prepared.clips.shape[2:])

        outputs = self.model.predict(frames)
        waveform, rate = self.postprocessor(outputs, prepared.fs)

        measurements = self.postprocessor.windowed_rates(
            waveform,
            prepared.fs,
            window_seconds=50,
            step_seconds=5,
        )

        return {
            "respiration_rate_bpm": float(rate),
            "fs": prepared.fs,
            "frames_used": prepared.frames_used,
            "chunks_used": n_chunks,
            "duration_seconds": round(n_chunks * chunk_len / prepared.fs, 2),
            "flow_method": self.config.flow_method,
            "roi": "full_frame",
            "waveform": [float(v) for v in waveform] if include_waveform else None,
            "measurements": measurements,
        }


@lru_cache(maxsize=1)
def get_pipeline() -> BreathingPipeline:
    """Create the pipeline once and reuse it for every request (FastAPI dependency)."""
    return BreathingPipeline()