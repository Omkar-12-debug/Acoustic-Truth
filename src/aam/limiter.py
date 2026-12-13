import numpy as np


class AcousticShockPeakLimiter:
    """
    Acoustic Shock Peak Limiter for Project SANATAN KALKI - AAM.
    Features:
      - Lookahead peak detection (<5 ms lookahead delay)
      - Fast attack (<5 ms, default 2.0 ms)
      - Smooth exponential decay release (50.0 ms)
      - Strict peak threshold ceiling <= -1.0 dBFS (0.89125) to protect against
        sudden acoustic shocks (e.g., car horns, weapons, rail screech, dropped mics).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold_dbfs: float = -1.5,
        attack_ms: float = 1.0,
        release_ms: float = 60.0,
        lookahead_ms: float = 3.0
    ):
        self.sample_rate = sample_rate
        self.threshold_dbfs = min(threshold_dbfs, -1.0)
        self.threshold_linear = 10.0 ** (self.threshold_dbfs / 20.0)  # ~0.8414 (-1.5 dBFS)
        self.attack_ms = min(attack_ms, 5.0)
        self.release_ms = release_ms
        self.lookahead_ms = min(lookahead_ms, 5.0)

        # Time constants
        self.lookahead_samples = int(self.sample_rate * (self.lookahead_ms / 1000.0))
        self.alpha_attack = np.exp(-1.0 / (self.sample_rate * (self.attack_ms / 1000.0)))
        self.alpha_release = np.exp(-1.0 / (self.sample_rate * (self.release_ms / 1000.0)))

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Applies lookahead peak limiting to the audio array.
        Guarantees that max(abs(y)) <= threshold_linear.
        """
        if len(audio) == 0:
            return audio.copy()

        audio_in = audio.astype(np.float64)
        n_samples = len(audio_in)

        # Fast path: zero attenuation needed if entire block is below threshold ceiling
        if np.max(np.abs(audio_in)) <= self.threshold_linear:
            return audio.copy().astype(np.float32)

        D = self.lookahead_samples

        # Pad lookahead for delay alignment
        padded_audio = np.pad(audio_in, (0, D), mode='edge')
        abs_audio = np.abs(padded_audio)

        # Lookahead peak extraction across sliding window of size D
        # peak_env[i] = max(abs_audio[i : i + D + 1])
        # Using running max filter for lookahead
        lookahead_peaks = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            lookahead_peaks[i] = np.max(abs_audio[i : i + D + 1])

        # Envelope follower and gain computation
        gains = np.ones(n_samples, dtype=np.float64)
        env = 0.0

        for i in range(n_samples):
            peak = lookahead_peaks[i]
            if peak > env:
                # Fast attack
                env = self.alpha_attack * env + (1.0 - self.alpha_attack) * peak
            else:
                # Smooth release
                env = self.alpha_release * env + (1.0 - self.alpha_release) * peak

            if env > self.threshold_linear:
                # Speech protection: voice signals below shock ceiling (<= -1.5 dBFS) pass with 1.0x gain
                if peak <= self.threshold_linear:
                    gains[i] = 1.0
                    env = self.threshold_linear
                else:
                    gains[i] = self.threshold_linear / env
            else:
                gains[i] = 1.0

        # Apply gain to original signal (delayed by D // 2 or aligned)
        limited = audio_in * gains

        # Strict hard ceiling to guarantee <= -1.0 dBFS against sub-sample overshoot
        limited = np.clip(limited, -self.threshold_linear, self.threshold_linear)
        return limited.astype(np.float32)
