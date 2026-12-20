"""Postprocessing: per-frame model outputs -> filtered waveform + breaths per minute.

Same maths as the AIR-400 `PostProcessor` (infant settings, FFT method) without PyTorch.
One change for production: the detrending step solves a sparse banded system instead of
inverting a dense N x N matrix. The result is identical, but memory and time grow
linearly with the video length instead of quadratically.
"""

from typing import Tuple

import numpy as np
import scipy.signal as signal
from scipy.sparse import identity, spdiags
from scipy.sparse.linalg import spsolve


class BreathingPostprocessor:
    """cumulative sum -> detrend -> band-pass -> FFT peak."""

    def __init__(self, band_hz: Tuple[float, float] = (0.3, 1.0), detrend_lambda: int = 100):
        self.low, self.high = band_hz
        self.detrend_lambda = detrend_lambda

    def __call__(self, predictions: np.ndarray, fs: int) -> Tuple[np.ndarray, float]:
        """Return (filtered waveform, respiration rate in breaths/min)."""
        # the model predicts the first derivative of the respiration signal -> integrate it
        sig = np.cumsum(np.asarray(predictions, dtype=np.float64).reshape(-1))
        sig = self.detrend(sig, self.detrend_lambda)
        sig = self.bandpass(sig, fs, self.low, self.high)
        return sig, self.fft_rate(sig, fs, self.low, self.high)

    @staticmethod
    def detrend(x: np.ndarray, lam: int = 100) -> np.ndarray:
        """Smoothness-priors detrending: x - (I + lam^2 D^T D)^-1 x, solved sparsely."""
        n = x.shape[0]
        if n < 3:
            return x
        ones = np.ones(n)
        d = spdiags(np.array([ones, -2 * ones, ones]), [0, 1, 2], n - 2, n).tocsr()
        a = (identity(n, format="csc") + lam**2 * (d.T @ d)).tocsc()
        return x - spsolve(a, x)

    @staticmethod
    def bandpass(x: np.ndarray, fs: int, low: float, high: float, order: int = 1) -> np.ndarray:
        """Butterworth band-pass (zero phase). Too-short signals are returned unchanged."""
        x = np.asarray(x).reshape(-1)
        if len(x) <= 9:
            return x
        b, a = signal.butter(order, [low / (0.5 * fs), high / (0.5 * fs)], btype="bandpass")
        return signal.filtfilt(b, a, np.double(x))

    @staticmethod
    def fft_rate(x: np.ndarray, fs: int, low: float, high: float) -> float:
        """Frequency of the strongest periodogram bin inside [low, high] Hz, in breaths/min."""
        x = np.asarray(x).reshape(-1)
        nfft = 1 if len(x) == 0 else 2 ** (len(x) - 1).bit_length()
        freqs, power = signal.periodogram(x, fs=fs, nfft=nfft, detrend=False)
        in_band = (freqs >= low) & (freqs <= high)
        if not in_band.any():
            return 0.0
        return float(freqs[in_band][np.argmax(power[in_band])] * 60.0)

    def windowed_rates(
        self,
        waveform: np.ndarray,
        fs: float,
        window_seconds: int = 10,
        step_seconds: int = 5,
    ) -> list[dict]:
        """Calculate BPM at regular intervals using overlapping windows."""
        waveform = np.asarray(waveform).reshape(-1)

        window_samples = int(round(window_seconds * fs))
        step_samples = int(round(step_seconds * fs))

        if len(waveform) < window_samples:
            return []

        results = []

        for start in range(0, len(waveform) - window_samples + 1, step_samples):
            end = start + window_samples
            window = waveform[start:end]

            bpm = self.fft_rate(window, fs, self.low, self.high)

            results.append({
                "timestamp_seconds": round(end / fs, 2),
                "respiration_rate_bpm": round(bpm, 2),
            })

        return results