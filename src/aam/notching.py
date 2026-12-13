import numpy as np
import scipy.signal as signal
from typing import List, Tuple, Optional


class DynamicSpectralNotcher:
    """
    Dynamic Narrowband Spectral Notcher for Project SANATAN KALKI - AAM.
    Detects persistent narrowband tonal drones (e.g. 50/60 Hz mains hum,
    engine drone, machine whine, rail squeal) and dynamically synthesizes
    high-Q biquad IIR notch filters:
      H(z) = (1 - 2*cos(w0)*z^-1 + z^-2) / (1 - 2*alpha*cos(w0)*z^-1 + (2*alpha - 1)*z^-2)
    where Q >= 8.0 ensures surgical attenuation without affecting speech formants.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        default_q: float = 20.0,
        persistence_threshold: float = 0.25,
        peak_prominence_db: float = 10.0,
        n_fft: int = 1024,
        hop_length: int = 256
    ):
        self.sample_rate = sample_rate
        self.default_q = max(default_q, 12.0)
        self.persistence_threshold = persistence_threshold
        self.peak_prominence_db = peak_prominence_db
        self.n_fft = n_fft
        self.hop_length = hop_length

    def detect_narrowband_tones(
        self,
        audio: np.ndarray,
        min_freq: float = 40.0,
        max_freq: float = 7500.0,
        max_tones: int = 5
    ) -> List[float]:
        """
        Detects persistent narrowband frequency peaks across STFT frames.
        Returns: list of detected tonal frequencies in Hz.
        """
        if len(audio) < self.n_fft:
            return []

        # Compute power spectrogram: signal.stft returns (frequencies, times, Zxx)
        freqs, _, stft = signal.stft(
            audio,
            fs=self.sample_rate,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length
        )
        psd_frames = np.abs(stft) ** 2  # (freq_bins, time_frames)
        mean_psd_db = 10.0 * np.log10(np.mean(psd_frames, axis=1) + 1e-12)

        # Baseline spectral envelope via median filtering (smoothes out formant broadband curves)
        median_envelope = signal.medfilt(mean_psd_db, kernel_size=31)
        relative_prominence = mean_psd_db - median_envelope

        # Frame persistence: proportion of frames where the bin is a local maximum
        is_local_max = np.zeros_like(psd_frames, dtype=bool)
        is_local_max[1:-1, :] = (psd_frames[1:-1, :] > psd_frames[:-2, :]) & (psd_frames[1:-1, :] > psd_frames[2:, :])
        persistence = np.mean(is_local_max, axis=1)  # (freq_bins,)

        # Identify candidate bins
        valid_freq_mask = (freqs >= min_freq) & (freqs <= max_freq)
        candidate_bins = np.where(
            valid_freq_mask &
            (relative_prominence >= self.peak_prominence_db) &
            (persistence >= self.persistence_threshold)
        )[0]

        if len(candidate_bins) == 0:
            return []

        # Sort candidate bins by prominence
        sorted_bins = candidate_bins[np.argsort(-relative_prominence[candidate_bins])]

        # Cluster neighboring bins to prevent duplicate notches for a single peak
        detected_freqs = []
        for b in sorted_bins:
            f_hz = float(freqs[b])
            if all(abs(f_hz - df) > 25.0 for df in detected_freqs):
                detected_freqs.append(f_hz)
                if len(detected_freqs) >= max_tones:
                    break

        return sorted(detected_freqs)

    def compute_notch_coefficients(
        self,
        f0_hz: float,
        q: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Dynamically computes ultra-narrow biquad IIR notch filter coefficients for target frequency f0:
          w0 = 2 * pi * f0 / fs
          alpha = 1 / (1 + tan(w0 / (2 * Q)))
          b = [1, -2 * cos(w0), 1]
          a = [1, -2 * alpha * cos(w0), 2 * alpha - 1]
        Guarantees Q >= 12.0 and bandwidth Delta f <= 50.0 Hz.
        """
        # Enforce ultra-narrow bandwidth Delta f <= 50 Hz and Q >= 12.0
        min_required_q = max(12.0, f0_hz / 50.0)
        q_factor = q if q is not None else self.default_q
        q_factor = max(q_factor, min_required_q)

        w0 = 2.0 * np.pi * (f0_hz / self.sample_rate)
        bw = w0 / q_factor
        alpha = 1.0 / (1.0 + np.tan(bw / 2.0))

        b = np.array([1.0, -2.0 * np.cos(w0), 1.0], dtype=np.float64)
        a = np.array([1.0, -2.0 * alpha * np.cos(w0), 2.0 * alpha - 1.0], dtype=np.float64)
        return b, a

    def process(
        self,
        audio: np.ndarray,
        target_frequencies: Optional[List[float]] = None,
        q: Optional[float] = None
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Detects and filters out narrowband interference tones.
        Returns:
          - filtered_audio: time-domain signal with tones removed
          - notched_freqs: list of frequencies that were filtered
        """
        if target_frequencies is None:
            notched_freqs = self.detect_narrowband_tones(audio)
        else:
            notched_freqs = target_frequencies

        if not notched_freqs:
            return audio.copy(), []

        out = audio.astype(np.float64)
        for f0 in notched_freqs:
            b, a = self.compute_notch_coefficients(f0, q=q)
            out = signal.lfilter(b, a, out)

        return out.astype(np.float32), notched_freqs
