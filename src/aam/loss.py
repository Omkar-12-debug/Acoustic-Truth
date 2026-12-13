import torch
import torch.nn as nn
from typing import List, Tuple


class SISDRLoss(nn.Module):
    """
    Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) Loss.
    Maximizes SI-SDR between clean target s and estimated signal s_hat.
    Loss = - SI-SDR(s, s_hat) in dB.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target: shape (batch, time)
        """
        # Zero-mean
        pred_zm = pred - torch.mean(pred, dim=-1, keepdim=True)
        target_zm = target - torch.mean(target, dim=-1, keepdim=True)

        # Optimal scaling factor: alpha = <pred, target> / ||target||^2
        dot = torch.sum(pred_zm * target_zm, dim=-1, keepdim=True)
        target_energy = torch.sum(target_zm ** 2, dim=-1, keepdim=True) + self.eps
        s_target = (dot / target_energy) * target_zm

        # Distortion
        e_noise = pred_zm - s_target

        s_target_pow = torch.sum(s_target ** 2, dim=-1) + self.eps
        e_noise_pow = torch.sum(e_noise ** 2, dim=-1) + self.eps

        si_sdr = 10.0 * torch.log10(s_target_pow / e_noise_pow)
        return -torch.mean(si_sdr)


class MultiResolutionSTFTLoss(nn.Module):
    """
    Multi-Resolution STFT Loss.
    Computes spectral convergence and log magnitude STFT loss
    across multiple FFT window resolutions (e.g., 512, 1024, 2048).
    """

    def __init__(
        self,
        fft_sizes: List[int] = [512, 1024, 2048],
        hop_sizes: List[int] = [128, 256, 512],
        win_lengths: List[int] = [400, 800, 1600],
        eps: float = 1e-7
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        self.eps = eps

    def _stft_mag(self, x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
        window = torch.hann_window(win, device=x.device)
        stft = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            return_complex=True
        )
        return torch.abs(stft) + self.eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            mag_pred = self._stft_mag(pred, n_fft, hop, win)
            mag_target = self._stft_mag(target, n_fft, hop, win)

            # Spectral convergence
            sc_loss = torch.norm(mag_target - mag_pred, p="fro") / (torch.norm(mag_target, p="fro") + self.eps)

            # Log magnitude loss
            log_loss = torch.mean(torch.abs(torch.log(mag_target) - torch.log(mag_pred)))

            total_loss += (sc_loss + log_loss)

        return total_loss / len(self.fft_sizes)


class CompositeAAMLoss(nn.Module):
    """
    Composite Loss for DC-CRN Speech Separation:
      L = L_SISDR(s, s_hat) + beta * L_MRSTFT(s, s_hat)
    """

    def __init__(self, beta: float = 0.5):
        super().__init__()
        self.beta = beta
        self.si_sdr = SISDRLoss()
        self.mr_stft = MultiResolutionSTFTLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_sdr = self.si_sdr(pred, target)
        loss_stft = self.mr_stft(pred, target)
        composite = loss_sdr + self.beta * loss_stft
        return composite, loss_sdr, loss_stft
