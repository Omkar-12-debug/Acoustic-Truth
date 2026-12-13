import os
from typing import Tuple, Optional, Union
import numpy as np
import scipy.signal as signal
import soundfile as sf
import torch


class SpatialMVDRBeamformer:
    """
    Spatial Minimum Variance Distortionless Response (MVDR) Beamformer
    designed for the ReSpeaker 4-Mic Circular Array HAT (radius = 42.5 mm).

    Look direction: theta_0 = 0 degrees (forward speech direction).
    Sampling rate: 16 kHz.
    """

    def __init__(
        self,
        radius_m: float = 0.0425,
        num_mics: int = 4,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        sound_speed_mps: float = 343.0,
        look_angle_deg: float = 0.0,
        diag_loading_eps: float = 1e-4
    ):
        self.radius_m = radius_m
        self.num_mics = num_mics
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.sound_speed_mps = sound_speed_mps
        self.look_angle_deg = look_angle_deg
        self.diag_loading_eps = diag_loading_eps

        # Circular geometry: mics at 0, 90, 180, 270 degrees
        self.mic_angles_rad = np.linspace(0, 2 * np.pi, num_mics, endpoint=False)
        self.mic_coords = np.zeros((num_mics, 3), dtype=np.float64)
        for m in range(num_mics):
            self.mic_coords[m, 0] = self.radius_m * np.cos(self.mic_angles_rad[m])
            self.mic_coords[m, 1] = self.radius_m * np.sin(self.mic_angles_rad[m])
            self.mic_coords[m, 2] = 0.0

        # Frequency bins for rfft (N_fft // 2 + 1)
        self.num_bins = n_fft // 2 + 1
        self.freqs = np.linspace(0, sample_rate / 2, self.num_bins)

        # Precompute steering vector for look angle theta_0
        self.steering_vectors = self._compute_steering_vector(self.look_angle_deg)
        self.window = np.hanning(self.win_length)

    def _compute_steering_vector(self, theta_deg: float) -> np.ndarray:
        """
        Computes steering vectors a(f) of shape (num_bins, num_mics).
        Target plane-wave propagation vector: u_0 = [cos(theta), sin(theta), 0].
        """
        theta_rad = np.radians(theta_deg)
        unit_vec = np.array([np.cos(theta_rad), np.sin(theta_rad), 0.0], dtype=np.float64)

        # Time-delay at each mic relative to reference sensor (Mic 0): tau_m = ((p_m - p_0) . u_0) / c
        rel_coords = self.mic_coords - self.mic_coords[0:1]
        delays = np.dot(rel_coords, unit_vec) / self.sound_speed_mps  # (num_mics,)

        # a_m(f) = exp(-j * 2 * pi * f * tau_m)
        phase = -2.0 * np.pi * np.outer(self.freqs, delays)  # (num_bins, num_mics)
        steering = np.exp(1j * phase)
        return steering

    def stft_4ch(self, audio_4ch: np.ndarray) -> np.ndarray:
        """
        Computes STFT for 4-channel audio.
        audio_4ch: shape (samples, 4) or (4, samples)
        Returns: X of shape (num_mics, num_bins, num_frames) complex64
        """
        if audio_4ch.shape[0] == self.num_mics and audio_4ch.shape[1] != self.num_mics:
            audio_4ch = audio_4ch.T

        audio_t = torch.from_numpy(audio_4ch.T).float()  # (4, samples)
        window = torch.hann_window(self.win_length)
        stft = torch.stft(
            audio_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True
        )  # (4, num_bins, num_frames)
        return stft.numpy()

    def istft(self, spec: np.ndarray, target_length: Optional[int] = None) -> np.ndarray:
        """
        Inverts monaural STFT spectrum back to time-domain audio.
        spec: shape (num_bins, num_frames)
        """
        spec_t = torch.from_numpy(spec).cfloat()
        window = torch.hann_window(self.win_length)
        audio = torch.istft(
            spec_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            length=target_length
        )
        return audio.numpy().astype(np.float32)

    def estimate_noise_covariance(
        self,
        stft_4ch: np.ndarray,
        vad_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Estimates spatial noise covariance matrix Phi_v(f) of shape (num_bins, 4, 4).
        stft_4ch: shape (4, num_bins, num_frames)
        vad_mask: optional boolean array of shape (num_frames,) where True = speech, False = noise.
        """
        num_mics, num_bins, num_frames = stft_4ch.shape

        if vad_mask is None or not np.any(~vad_mask):
            # Energy-based VAD: bottom 5% lowest frame energies are considered ambient noise floor
            frame_energies = np.sum(np.abs(stft_4ch[0]) ** 2, axis=0)
            threshold = np.percentile(frame_energies, 5)
            noise_indices = np.where(frame_energies <= threshold)[0]
        else:
            noise_indices = np.where(~vad_mask)[0]

        if len(noise_indices) == 0:
            noise_indices = np.arange(num_frames)

        noise_stft = stft_4ch[:, :, noise_indices]  # (4, num_bins, N_noise)

        # Transpose to (num_bins, N_noise, 4, 1)
        # X: (num_bins, N_noise, 4)
        X_n = np.transpose(noise_stft, (1, 2, 0))  # (num_bins, N_noise, 4)
        
        # Batch outer product over frames: Phi_v(f) = (1/N) * sum_t (X * X^H)
        X_h = np.conj(X_n[:, :, :, np.newaxis])    # (num_bins, N_noise, 4, 1)
        X_v = X_n[:, :, np.newaxis, :]             # (num_bins, N_noise, 1, 4)
        cov_frames = np.matmul(X_h, X_v)           # (num_bins, N_noise, 4, 4)
        phi_v = np.mean(cov_frames, axis=1)        # (num_bins, 4, 4)

        # Diagonal loading for numerical stability
        eye = np.eye(num_mics, dtype=np.complex128)
        for f in range(num_bins):
            trace_val = np.real(np.trace(phi_v[f]))
            phi_v[f] += max(self.diag_loading_eps * trace_val, 1e-6) * eye

        return phi_v

    def compute_weights(self, phi_v: np.ndarray) -> np.ndarray:
        """
        Computes optimal MVDR filter weights w(f) = [Phi_v^-1 a(f)] / [a(f)^H Phi_v^-1 a(f)].
        Returns: weights of shape (num_bins, 4)
        """
        weights = np.zeros((self.num_bins, self.num_mics), dtype=np.complex128)

        for f in range(self.num_bins):
            a_f = self.steering_vectors[f]  # (4,)
            inv_phi = np.linalg.pinv(phi_v[f])  # (4, 4)

            numerator = np.dot(inv_phi, a_f)  # (4,)
            denominator = np.dot(np.conj(a_f), numerator)  # scalar

            if np.abs(denominator) > 1e-12:
                weights[f] = numerator / denominator
            else:
                weights[f] = a_f / self.num_mics

        return weights

    def process(
        self,
        audio_4ch: np.ndarray,
        vad_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executes full spatial MVDR beamforming pipeline:
          1. STFT across 4 channels
          2. Noise covariance estimation
          3. MVDR weight computation
          4. Spatial filtering: Y_bf(t, f) = w(f)^H X(t, f)
          5. iSTFT synthesis
        Returns:
          - y_bf: beamformed time-domain signal (samples,)
          - Y_bf_spec: complex beamformed STFT spectrum (num_bins, num_frames)
        """
        orig_length = audio_4ch.shape[0] if audio_4ch.ndim > 1 and audio_4ch.shape[1] == 4 else audio_4ch.shape[1]
        stft_4ch = self.stft_4ch(audio_4ch)  # (4, num_bins, num_frames)

        phi_v = self.estimate_noise_covariance(stft_4ch, vad_mask=vad_mask)
        weights = self.compute_weights(phi_v)  # (num_bins, 4)

        # Beamforming: Y_bf(f, t) = sum_m w_m*(f) * X_m(f, t)
        # weights: (num_bins, 4) -> conj -> (4, num_bins, 1)
        w_conj = np.conj(weights.T)[:, :, np.newaxis]
        Y_bf_spec = np.sum(w_conj * stft_4ch, axis=0)  # (num_bins, num_frames)

        y_bf = self.istft(Y_bf_spec, target_length=orig_length)
        return y_bf, Y_bf_spec
