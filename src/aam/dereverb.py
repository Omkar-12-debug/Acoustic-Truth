import numpy as np
import scipy.signal as signal
from typing import Tuple, Optional, Dict, Any
import torch


class LateReflectionDereverberator:
    """
    Causal Late-Reflection Dereverberation DSP module for Project SANATAN KALKI - AAM.
    Suppresses late reverberation in reflective enclosures (Office / Cafe Public)
    using causal spectral subtraction of the estimated late reverberant energy tail.

    Late reflection model:
      E_rev(t, f) = decay * E_rev(t-1, f) + (1 - decay) * |X(t - D, f)|^2
    where D is the early-reflection delay boundary (typically 30-50 ms),
    and decay corresponds to the room reverberation time RT60.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        delay_frames: int = 4,      # ~40 ms boundary between early and late reflections
        decay_factor: float = 0.65,  # Late reverberant tail decay rate
        suppression_factor: float = 0.50,
        spectral_floor: float = 0.15
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.delay_frames = delay_frames
        self.decay_factor = decay_factor
        self.suppression_factor = suppression_factor
        self.spectral_floor = spectral_floor

    def process(
        self,
        audio: np.ndarray,
        decay_factor: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Suppresses late reverberant reflections from monaural speech signal.
        audio: 1D numpy array of shape (samples,)
        Returns:
          - dereverberated_audio: (samples,)
          - telemetry: dictionary of dereverberation metrics
        """
        if len(audio) < self.win_length:
            return audio.copy(), {"dereverb_attenuation_db": 0.0}

        decay = decay_factor if decay_factor is not None else self.decay_factor
        orig_length = len(audio)

        audio_t = torch.from_numpy(audio).float()
        window = torch.hann_window(self.win_length)
        stft = torch.stft(
            audio_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True
        )  # (num_bins, num_frames)

        mag = torch.abs(stft).numpy()    # (F, T)
        phase = torch.angle(stft).numpy()  # (F, T)
        F, T = mag.shape

        power = mag ** 2
        late_rev_est = np.zeros_like(power)

        # Causal recursive estimation of late reverberant power
        for t in range(self.delay_frames, T):
            delayed_power = power[:, t - self.delay_frames]
            late_rev_est[:, t] = decay * late_rev_est[:, t - 1] + (1.0 - decay) * delayed_power

        # Spectral subtraction gain with spectral floor
        snr_prio = power / (late_rev_est * self.suppression_factor + 1e-8)
        gain = np.clip(1.0 - 1.0 / (snr_prio + 1e-4), self.spectral_floor, 1.0)

        # Apply gain
        enhanced_mag = mag * gain
        enhanced_stft = enhanced_mag * np.exp(1j * phase)

        # iSTFT synthesis
        enhanced_t = torch.from_numpy(enhanced_stft).cfloat()
        out_audio = torch.istft(
            enhanced_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            length=orig_length
        ).numpy().astype(np.float32)

        # Energy reduction telemetry
        in_energy = float(np.mean(audio ** 2) + 1e-12)
        out_energy = float(np.mean(out_audio ** 2) + 1e-12)
        atten_db = round(float(10.0 * np.log10(in_energy / out_energy)), 2)

        telemetry = {
            "dereverb_applied": True,
            "dereverb_decay": decay,
            "dereverb_attenuation_db": atten_db
        }

        return out_audio, telemetry
