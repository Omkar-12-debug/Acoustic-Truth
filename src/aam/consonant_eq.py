import numpy as np
import scipy.signal as signal
from typing import Tuple, Optional


class HumanConsonantPeakingEQ:
    """
    Human Consonant-Band Peaking Equalizer for Project SANATAN KALKI - AAM.
    Operates at fc = 3.0 kHz, Q = 1.2 (spanning 2.0 kHz to 4.0 kHz) to reinforce
    consonant intelligibility and preserve Indic retroflexes (ट, ठ, ड)
    and unvoiced aspirates (ख, छ, थ, फ).

    Dynamic Gain Scaling:
      - Noise Level <= 65 dBA: Base Intelligibility Presence Boost = +2.5 dB
      - Noise Level > 65 dBA:
          Gain_boost = min(+9.0, 3.0 + ((Noise Level - 65) / 5.0) * 1.5) dB
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        center_freq_hz: float = 3000.0,
        q_factor: float = 1.2,
        noise_threshold_dba: float = 65.0,
        max_boost_db: float = 6.0,
        base_presence_boost_db: float = 2.5
    ):
        self.sample_rate = sample_rate
        self.center_freq_hz = center_freq_hz
        self.q_factor = q_factor
        self.noise_threshold_dba = noise_threshold_dba
        self.max_boost_db = max_boost_db
        self.base_presence_boost_db = base_presence_boost_db

    def calculate_gain_db(self, ambient_spl_dba: float) -> float:
        """Calculates dynamic boost gain according to ambient noise level."""
        if ambient_spl_dba <= self.noise_threshold_dba:
            # Base Intelligibility Presence Boost of +2.5 dB centered at 3 kHz (Q = 1.2)
            # reinforces consonant clarity, retroflexes, and unvoiced aspirates even in quiet rooms
            return self.base_presence_boost_db
        boost = 3.0 + ((ambient_spl_dba - self.noise_threshold_dba) / 5.0) * 1.5
        return float(min(self.max_boost_db, boost))

    def compute_biquad_peaking_coefficients(
        self,
        gain_db: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes standard biquad peaking equalizer coefficients (Audio EQ Cookbook):
          A = 10^(gain_db / 40)
          w0 = 2 * pi * fc / fs
          alpha = sin(w0) / (2 * Q)
        """
        if abs(gain_db) < 1e-4:
            return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])

        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * (self.center_freq_hz / self.sample_rate)
        cos_w0 = np.cos(w0)
        sin_w0 = np.sin(w0)
        alpha = sin_w0 / (2.0 * self.q_factor)

        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        return b, a

    def process(
        self,
        audio: np.ndarray,
        ambient_spl_dba: float = 70.0
    ) -> Tuple[np.ndarray, float]:
        """
        Applies consonant-band peaking EQ dynamically conditioned on ambient noise.
        Returns:
          - enhanced_audio: filtered audio signal
          - applied_gain_db: the boost gain applied
        """
        gain_db = self.calculate_gain_db(ambient_spl_dba)
        if abs(gain_db) < 1e-4:
            return audio.copy(), 0.0

        b, a = self.compute_biquad_peaking_coefficients(gain_db)
        out = signal.lfilter(b, a, audio.astype(np.float64))

        # Soft saturation via np.tanh above 0.80 to prevent digital clipping while maintaining 1.0x gain on normal speech
        max_amp = float(np.max(np.abs(out)))
        if max_amp > 0.80:
            abs_out = np.abs(out)
            knee = 0.80
            headroom = 0.15
            compressed = knee + headroom * np.tanh((abs_out - knee) / headroom)
            out = np.where(abs_out > knee, np.sign(out) * compressed, out)

        return out.astype(np.float32), round(gain_db, 2)
