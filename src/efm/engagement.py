import collections
from typing import Tuple, Dict, Any, Optional
import numpy as np


class VocalEngagementProfiler:
    """
    Vocal Activity & Engagement Profiler for Project SANATAN KALKI - EFM.
    Calculates:
      1. Short-Time Energy (STE) and Spectral Flatness Measure (SFM)
      2. Estimated Instantaneous SNR and Ambient Sound Pressure Level (SPL dBA)
      3. Rolling 60-second Vocal Activity Ratio (VAR)
      4. Contextual Engagement State: 'Passive Presence' vs 'Active Participation'
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
        window_duration_sec: float = 60.0,
        spl_calibration_offset_db: float = 94.0,
        high_noise_threshold_dba: float = 65.0,
        var_speech_threshold: float = 0.05
    ):
        self.sample_rate = sample_rate
        self.frame_len = int(sample_rate * (frame_ms / 1000.0))  # 400
        self.hop_len = int(sample_rate * (hop_ms / 1000.0))      # 160
        self.window_duration_sec = window_duration_sec
        self.spl_calibration_offset_db = spl_calibration_offset_db
        self.high_noise_threshold_dba = high_noise_threshold_dba
        self.var_speech_threshold = var_speech_threshold

        self.window = np.hanning(self.frame_len)
        self.max_window_frames = int(window_duration_sec / (hop_ms / 1000.0))  # 6000 frames
        self.rolling_frame_history = collections.deque(maxlen=self.max_window_frames)

    def _compute_ste_and_sfm(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates short-time energy (STE) and spectral flatness measure (SFM)."""
        if len(audio) < self.frame_len:
            pad = np.zeros(self.frame_len - len(audio), dtype=audio.dtype)
            audio = np.concatenate([audio, pad])

        frames = np.lib.stride_tricks.sliding_window_view(audio, self.frame_len)[::self.hop_len]
        windowed = frames * self.window
        ste = np.mean(windowed ** 2, axis=1)

        # Power spectrum for spectral flatness
        spec = np.abs(np.fft.rfft(windowed, n=512, axis=1)) ** 2 + 1e-12
        geom_mean = np.exp(np.mean(np.log(spec), axis=1))
        arith_mean = np.mean(spec, axis=1)
        sfm = np.clip(geom_mean / arith_mean, 0.0, 1.0)

        return ste, sfm

    def analyze_audio(
        self,
        audio: np.ndarray,
        update_rolling_history: bool = True
    ) -> Dict[str, Any]:
        """
        Analyzes audio buffer:
          - Estimates ambient SPL in dBA
          - Estimates instantaneous SNR in dB
          - Updates rolling 60s VAR history
          - Evaluates engagement state ('Passive Presence' vs 'Active Participation')
        """
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        ste, sfm = self._compute_ste_and_sfm(audio)

        # Speech frames: harmonic structure (low spectral flatness) with audible energy
        is_speech_frame = (ste > 1e-5) & (sfm < 0.35)

        if update_rolling_history:
            self.rolling_frame_history.extend(is_speech_frame.tolist())

        # Ambient noise floor tracked via lower energy percentiles
        noise_ste = ste[~is_speech_frame] if np.any(~is_speech_frame) else ste
        p_noise = max(float(np.percentile(noise_ste, 25)), 1e-10)

        # Active speech power
        speech_ste = ste[is_speech_frame] if np.any(is_speech_frame) else ste
        p_speech = max(float(np.mean(speech_ste)), 1e-10)

        # Instantaneous SNR (dB)
        snr_db = round(10.0 * np.log10(p_speech / p_noise), 1)

        # Approximate ambient SPL (dBA) referenced to calibrated full scale
        rms = max(float(np.sqrt(np.mean(audio ** 2))), 1e-8)
        ambient_spl_db = round(20.0 * np.log10(rms) + self.spl_calibration_offset_db, 1)

        # Compute rolling Vocal Activity Ratio (VAR)
        if len(self.rolling_frame_history) > 0:
            var = sum(self.rolling_frame_history) / len(self.rolling_frame_history)
        else:
            var = float(np.mean(is_speech_frame))
        var = round(float(var), 3)

        # Business Logic:
        # If background sound level > 65 dBA and VAR < 0.05, assign 'Passive Presence'.
        # Otherwise, if speech is actively detected (VAR >= 0.05), assign 'Active Participation'.
        if ambient_spl_db > self.high_noise_threshold_dba and var < self.var_speech_threshold:
            status_flag = "Passive Presence"
        elif var >= self.var_speech_threshold:
            status_flag = "Active Participation"
        else:
            status_flag = "Passive Presence"

        return {
            "ambient_spl_db": ambient_spl_db,
            "snr_db": snr_db,
            "vocal_activity_ratio": var,
            "status_flag": status_flag
        }
