import torch
import torch.nn as nn
import torchaudio
from typing import Tuple, Union, Optional
import numpy as np


class AudioFeatureExtractor(nn.Module):
    """
    Forensic Audio Feature Extractor for Project SANATAN KALKI - EFM.
    Extracts:
      1. 128-band log-Mel Spectrograms
      2. 40-dimensional MFCCs (static, delta, delta-delta)
    Applies dynamic Cepstral Mean & Variance Normalization (CMVN).

    Configuration:
      - Sample Rate: 16 kHz
      - Window size: 25 ms (400 samples)
      - Hop size: 10 ms (160 samples)
      - Window type: Hann
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        win_ms: float = 25.0,
        hop_ms: float = 10.0,
        n_fft: int = 1024,
        n_mels: int = 128,
        n_mfcc_static: int = 14,
        eps: float = 1e-6
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.win_length = int(sample_rate * (win_ms / 1000.0))  # 400 samples
        self.hop_length = int(sample_rate * (hop_ms / 1000.0))  # 160 samples
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.n_mfcc_static = n_mfcc_static
        self.eps = eps

        # MelSpectrogram transform
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0
        )

        # MFCC transform
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=self.n_mfcc_static,
            melkwargs={
                "n_fft": self.n_fft,
                "win_length": self.win_length,
                "hop_length": self.hop_length,
                "n_mels": 40,
                "power": 2.0
            }
        )

    @staticmethod
    def apply_cmvn(features: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Applies Cepstral Mean and Variance Normalization across time frames.
        features: Tensor of shape (..., F, T)
        """
        mean = features.mean(dim=-1, keepdim=True)
        std = features.std(dim=-1, keepdim=True)
        return (features - mean) / (std + eps)

    def apply_spectral_subtraction(
        self,
        mel: torch.Tensor,
        alpha: float = 0.8,
        beta: float = 0.05
    ) -> torch.Tensor:
        """
        Applies dynamic spectral subtraction across Mel energy frames.
        Estimates stationary background noise floor from the lowest 10% energy frames
        and subtracts it from all frames:
          S_sub(f, t) = max(S(f, t) - alpha * N(f), beta * S(f, t))
        """
        if mel.shape[-1] > 5:
            k = max(1, int(0.10 * mel.shape[-1]))
            noise_floor, _ = torch.topk(mel, k=k, dim=-1, largest=False)
            noise_est = noise_floor.mean(dim=-1, keepdim=True)
            mel_sub = torch.maximum(mel - alpha * noise_est, beta * mel)
            return mel_sub
        return mel

    def extract_log_mel(
        self,
        waveform: torch.Tensor,
        normalize: bool = True,
        spectral_subtraction: bool = False
    ) -> torch.Tensor:
        """
        Extracts 128-band log-Mel spectrogram with optional dynamic spectral subtraction.
        waveform: Tensor of shape (batch, time) or (batch, 1, time)
        Returns: Tensor of shape (batch, 1, 128, time_frames)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        mel = self.mel_spectrogram(waveform)
        if spectral_subtraction:
            mel = self.apply_spectral_subtraction(mel)

        log_mel = torch.log(torch.clamp(mel, min=self.eps))

        if normalize:
            log_mel = self.apply_cmvn(log_mel, eps=self.eps)

        if log_mel.dim() == 3:
            log_mel = log_mel.unsqueeze(1)  # (batch, 1, 128, time_frames)

        return log_mel

    def extract_mfcc(
        self,
        waveform: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Extracts 40-dimensional MFCCs:
          - 14 static coefficients
          - 13 delta coefficients (excluding 0th delta)
          - 13 delta-delta coefficients
        Total = 40 dimensions per frame.
        waveform: Tensor of shape (batch, time) or (batch, 1, time)
        Returns: Tensor of shape (batch, 40, time_frames)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        static_mfcc = self.mfcc_transform(waveform)  # (batch, 14, T)
        deltas = torchaudio.functional.compute_deltas(static_mfcc)[:, 1:, :]  # (batch, 13, T)
        delta_deltas = torchaudio.functional.compute_deltas(deltas)  # (batch, 13, T)

        mfcc_40d = torch.cat([static_mfcc, deltas, delta_deltas], dim=1)  # (batch, 40, T)

        if normalize:
            mfcc_40d = self.apply_cmvn(mfcc_40d, eps=self.eps)

        return mfcc_40d

    def forward(
        self,
        waveform: Union[torch.Tensor, np.ndarray]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts both 128-band log-Mel spectrogram and 40-D MFCCs.
        """
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform).float()

        log_mel = self.extract_log_mel(waveform)
        mfcc = self.extract_mfcc(waveform)

        return log_mel, mfcc


def extract_features(
    audio: Union[torch.Tensor, np.ndarray],
    sample_rate: int = 16000
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Helper functional interface for feature extraction."""
    extractor = AudioFeatureExtractor(sample_rate=sample_rate)
    with torch.no_grad():
        return extractor(audio)
