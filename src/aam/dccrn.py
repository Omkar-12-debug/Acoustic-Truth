import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional, Union


class CausalComplexConv2d(nn.Module):
    """
    Causal Complex 2D Convolution.
    Enforces causality by padding time frames strictly on the left (past frames).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (5, 2),
        stride: Tuple[int, int] = (2, 1),
        padding: Tuple[int, int] = (2, 0),
        bias: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding_freq = padding[0]
        self.time_pad = kernel_size[1] - 1  # Causal time padding on left

        self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=(self.padding_freq, 0), bias=False)
        self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=(self.padding_freq, 0), bias=False)
        if bias:
            self.bias_r = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
            self.bias_i = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        else:
            self.register_parameter("bias_r", None)
            self.register_parameter("bias_i", None)

    def forward(self, xr: torch.Tensor, xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Causal left padding on time dimension: (left, right, top, bottom) -> (pad_left, 0, 0, 0)
        if self.time_pad > 0:
            xr = F.pad(xr, (self.time_pad, 0, 0, 0))
            xi = F.pad(xi, (self.time_pad, 0, 0, 0))

        yr = self.conv_r(xr) - self.conv_i(xi)
        yi = self.conv_r(xi) + self.conv_i(xr)
        if self.bias_r is not None:
            yr = yr + self.bias_r
            yi = yi + self.bias_i
        return yr, yi


class CausalComplexConvTranspose2d(nn.Module):
    """
    Causal Complex 2D Transposed Convolution with causal left cropping.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (5, 2),
        stride: Tuple[int, int] = (2, 1),
        padding: Tuple[int, int] = (2, 0),
        output_padding: Tuple[int, int] = (0, 0),
        bias: bool = True
    ):
        super().__init__()
        self.time_pad = kernel_size[1] - 1
        self.conv_tr_r = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=False
        )
        self.conv_tr_i = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=False
        )
        if bias:
            self.bias_r = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
            self.bias_i = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        else:
            self.register_parameter("bias_r", None)
            self.register_parameter("bias_i", None)

    def forward(self, xr: torch.Tensor, xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        yr = self.conv_tr_r(xr) - self.conv_tr_i(xi)
        yi = self.conv_tr_r(xi) + self.conv_tr_i(xr)
        if self.bias_r is not None:
            yr = yr + self.bias_r
            yi = yi + self.bias_i

        # Remove future frame leak from deconvolution
        if self.time_pad > 0:
            yr = yr[:, :, :, :-self.time_pad]
            yi = yi[:, :, :, :-self.time_pad]

        return yr, yi


class CausalComplexLSTM(nn.Module):
    """
    Causal Complex LSTM operating on complex hidden states.
    Strictly unidirectional (no future lookahead).
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm_r = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.lstm_i = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=False)

    def forward(
        self,
        xr: torch.Tensor,
        xi: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        xr, xi: shape (B, T, input_size)
        Returns: yr, yi of shape (B, T, hidden_size)
        """
        # Complex LSTM: yr = LSTM_r(xr) - LSTM_i(xi), yi = LSTM_r(xi) + LSTM_i(xr)
        r_r, _ = self.lstm_r(xr)
        r_i, _ = self.lstm_r(xi)
        i_r, _ = self.lstm_i(xr)
        i_i, _ = self.lstm_i(xi)

        yr = r_r - i_i
        yi = r_i + i_r
        return yr, yi


class CausalDCCRN(nn.Module):
    """
    Causal Deep Complex Convolutional Recurrent Network (DC-CRN) for Speech Separation.
    Operates on complex STFT inputs (257 bins, 16 kHz).
    Predicts a Complex Ratio Mask (CRM) M = M_r + j M_i.
    Enhanced Spectrum: S_hat = M * Y_bf.
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.num_bins = n_fft // 2 + 1  # 257

        # Complex Conv2d Encoder
        # Input: (B, 1, 257, T) real and imag
        self.enc1 = CausalComplexConv2d(1, 16, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0))   # 257 -> 129
        self.bn1_r = nn.BatchNorm2d(16)
        self.bn1_i = nn.BatchNorm2d(16)

        self.enc2 = CausalComplexConv2d(16, 32, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0))  # 129 -> 65
        self.bn2_r = nn.BatchNorm2d(32)
        self.bn2_i = nn.BatchNorm2d(32)

        self.enc3 = CausalComplexConv2d(32, 64, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0))  # 65 -> 33
        self.bn3_r = nn.BatchNorm2d(64)
        self.bn3_i = nn.BatchNorm2d(64)

        self.enc4 = CausalComplexConv2d(64, 64, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0))  # 33 -> 17
        self.bn4_r = nn.BatchNorm2d(64)
        self.bn4_i = nn.BatchNorm2d(64)

        # Causal Complex LSTM Bottleneck: project 64 * 17 = 1088 -> 128
        self.lstm_proj_in_r = nn.Linear(64 * 17, 128)
        self.lstm_proj_in_i = nn.Linear(64 * 17, 128)
        self.lstm = CausalComplexLSTM(input_size=128, hidden_size=128, num_layers=2)
        self.lstm_proj_out_r = nn.Linear(128, 64 * 17)
        self.lstm_proj_out_i = nn.Linear(128, 64 * 17)

        # Complex ConvTranspose2d Decoder with skip connections
        self.dec4 = CausalComplexConvTranspose2d(128, 64, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(0, 0)) # 17 -> 33
        self.bn4_dec_r = nn.BatchNorm2d(64)
        self.bn4_dec_i = nn.BatchNorm2d(64)

        self.dec3 = CausalComplexConvTranspose2d(128, 32, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(0, 0)) # 33 -> 65
        self.bn3_dec_r = nn.BatchNorm2d(32)
        self.bn3_dec_i = nn.BatchNorm2d(32)

        self.dec2 = CausalComplexConvTranspose2d(64, 16, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(0, 0))  # 65 -> 129
        self.bn2_dec_r = nn.BatchNorm2d(16)
        self.bn2_dec_i = nn.BatchNorm2d(16)

        self.dec1 = CausalComplexConvTranspose2d(32, 1, kernel_size=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(0, 0))   # 129 -> 257

        self.prelu = nn.PReLU()

        # Initialize dec1 to pass-through bias so training starts stable
        nn.init.zeros_(self.dec1.conv_tr_r.weight)
        nn.init.zeros_(self.dec1.conv_tr_i.weight)
        nn.init.constant_(self.dec1.bias_r, 1.5)
        nn.init.zeros_(self.dec1.bias_i)

    def _forward_mask_core(
        self,
        xr: torch.Tensor,
        xi: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Core DC-CRN mask estimator for inputs xr, xi of shape (B, 1, 257, T)."""
        B, C, F_bins, T_steps = xr.shape

        # Encoder
        e1_r, e1_i = self.enc1(xr, xi)
        e1_r, e1_i = self.prelu(self.bn1_r(e1_r)), self.prelu(self.bn1_i(e1_i))

        e2_r, e2_i = self.enc2(e1_r, e1_i)
        e2_r, e2_i = self.prelu(self.bn2_r(e2_r)), self.prelu(self.bn2_i(e2_i))

        e3_r, e3_i = self.enc3(e2_r, e2_i)
        e3_r, e3_i = self.prelu(self.bn3_r(e3_r)), self.prelu(self.bn3_i(e3_i))

        e4_r, e4_i = self.enc4(e3_r, e3_i)
        e4_r, e4_i = self.prelu(self.bn4_r(e4_r)), self.prelu(self.bn4_i(e4_i))

        # Flatten frequency and channel for LSTM: (B, C*F, T) -> (B, T, C*F)
        b, c, f, t = e4_r.shape
        lstm_in_r = e4_r.permute(0, 3, 1, 2).contiguous().view(b, t, -1)
        lstm_in_i = e4_i.permute(0, 3, 1, 2).contiguous().view(b, t, -1)

        # Complex linear projection to 128
        p_in_r = self.lstm_proj_in_r(lstm_in_r) - self.lstm_proj_in_i(lstm_in_i)
        p_in_i = self.lstm_proj_in_r(lstm_in_i) + self.lstm_proj_in_i(lstm_in_r)

        lstm_out_r, lstm_out_i = self.lstm(p_in_r, p_in_i)

        # Complex linear projection back to 1088
        p_out_r = self.lstm_proj_out_r(lstm_out_r) - self.lstm_proj_out_i(lstm_out_i)
        p_out_i = self.lstm_proj_out_r(lstm_out_i) + self.lstm_proj_out_i(lstm_out_r)

        # Unflatten back to (B, C, F, T)
        lstm_out_r = p_out_r.view(b, t, c, f).permute(0, 2, 3, 1).contiguous()
        lstm_out_i = p_out_i.view(b, t, c, f).permute(0, 2, 3, 1).contiguous()

        # Decoder with U-Net skips
        d4_in_r = torch.cat([lstm_out_r, e4_r], dim=1)
        d4_in_i = torch.cat([lstm_out_i, e4_i], dim=1)
        d4_r, d4_i = self.dec4(d4_in_r, d4_in_i)
        d4_r, d4_i = self.prelu(self.bn4_dec_r(d4_r)), self.prelu(self.bn4_dec_i(d4_i))

        d3_in_r = torch.cat([d4_r, e3_r], dim=1)
        d3_in_i = torch.cat([d4_i, e3_i], dim=1)
        d3_r, d3_i = self.dec3(d3_in_r, d3_in_i)
        d3_r, d3_i = self.prelu(self.bn3_dec_r(d3_r)), self.prelu(self.bn3_dec_i(d3_i))

        d2_in_r = torch.cat([d3_r, e2_r], dim=1)
        d2_in_i = torch.cat([d3_i, e2_i], dim=1)
        d2_r, d2_i = self.dec2(d2_in_r, d2_in_i)
        d2_r, d2_i = self.prelu(self.bn2_dec_r(d2_r)), self.prelu(self.bn2_dec_i(d2_i))

        d1_in_r = torch.cat([d2_r, e1_r], dim=1)
        d1_in_i = torch.cat([d2_i, e1_i], dim=1)
        mr, mi = self.dec1(d1_in_r, d1_in_i)

        # Match dimensions exactly if padding trimmed frames
        if mr.shape[2] != F_bins:
            mr = F.interpolate(mr, size=(F_bins, mr.shape[3]), mode='nearest')
            mi = F.interpolate(mi, size=(F_bins, mi.shape[3]), mode='nearest')
        if mr.shape[3] < T_steps:
            mr = F.pad(mr, (0, T_steps - mr.shape[3]))
            mi = F.pad(mi, (0, T_steps - mi.shape[3]))
        elif mr.shape[3] > T_steps:
            mr = mr[:, :, :, :T_steps]
            mi = mi[:, :, :, :T_steps]

        # CRM bounding via tanh
        mr = torch.tanh(mr)
        mi = torch.tanh(mi)

        # Spectral mask floor: alpha = 0.15 (-16.5 dB suppression ceiling)
        # Guarantees that speech formants can NEVER be completely zeroed or over-suppressed
        alpha = 0.15
        mag = torch.sqrt(mr ** 2 + mi ** 2)
        safe_mag = torch.clamp(mag, min=1e-8)
        scale = torch.where(mag < alpha, alpha / safe_mag, torch.ones_like(mag))
        mr = mr * scale
        mi = mi * scale
        zero_mask = (mag < 1e-8)
        if zero_mask.any():
            mr = torch.where(zero_mask, torch.full_like(mr, alpha), mr)
        return mr, mi

    def forward_mask(
        self,
        xr: torch.Tensor,
        xi: Optional[torch.Tensor] = None
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Supports:
          1. Complex STFT input tensor of shape [B, 2, T, F] (Channel 0 = Real, Channel 1 = Imaginary).
             Returns Complex Ratio Mask of shape [B, 2, T, F].
          2. Separate real and imag tensors xr, xi of shape [B, 1, 257, T].
             Returns mr, mi of shape [B, 1, 257, T].
        """
        if xi is None:
            # xr is [B, 2, T, F]
            xr_in = xr[:, 0:1, :, :].permute(0, 1, 3, 2).contiguous()
            xi_in = xr[:, 1:2, :, :].permute(0, 1, 3, 2).contiguous()
            mr_core, mi_core = self._forward_mask_core(xr_in, xi_in)
            mr_out = mr_core.permute(0, 1, 3, 2).contiguous()
            mi_out = mi_core.permute(0, 1, 3, 2).contiguous()
            mask = torch.cat([mr_out, mi_out], dim=1)  # [B, 2, T, F]
            return mask
        else:
            return self._forward_mask_core(xr, xi)

    def forward(
        self,
        xr: torch.Tensor,
        xi: Optional[torch.Tensor] = None
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Enhances complex spectrum via Complex Ratio Mask (CRM):
          S_hat_r = M_r * X_r - M_i * X_i
          S_hat_i = M_r * X_i + M_i * X_r
        Ensures the forward pass output matches the exact shape of the input mask before complex multiplication.
        """
        if xi is None:
            # Complex STFT input matches [B, 2, T, F] (Channel 0 = Real, Channel 1 = Imaginary)
            mask = self.forward_mask(xr)
            assert mask.shape == xr.shape, f"Mask shape {mask.shape} does not match input shape {xr.shape}"

            mr = mask[:, 0:1, :, :]
            mi = mask[:, 1:2, :, :]
            x_real = xr[:, 0:1, :, :]
            x_imag = xr[:, 1:2, :, :]

            s_hat_r = mr * x_real - mi * x_imag
            s_hat_i = mr * x_imag + mi * x_real
            return torch.cat([s_hat_r, s_hat_i], dim=1)  # [B, 2, T, F]
        else:
            mr, mi = self.forward_mask(xr, xi)
            s_hat_r = mr * xr - mi * xi
            s_hat_i = mr * xi + mi * xr
            return s_hat_r, s_hat_i

    def _enhance_chunk(
        self,
        audio_chunk: torch.Tensor,
        dev: torch.device,
        out_len: int
    ) -> torch.Tensor:
        """Processes a single <= 2.0s chunk through STFT -> DC-CRN -> iSTFT."""
        window = torch.hann_window(self.win_length, device=dev)
        stft = torch.stft(
            audio_chunk,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True
        )  # (B, F, T)

        # Reshape to [B, 2, T, F] (Channel 0 = Real, Channel 1 = Imaginary)
        xr_tf = stft.real.transpose(1, 2).unsqueeze(1)  # (B, 1, T, F)
        xi_tf = stft.imag.transpose(1, 2).unsqueeze(1)  # (B, 1, T, F)
        x_in = torch.cat([xr_tf, xi_tf], dim=1)         # (B, 2, T, F)

        s_hat = self.forward(x_in)                      # [B, 2, T, F]

        s_hat_r = s_hat[:, 0].transpose(1, 2).contiguous()  # (B, F, T)
        s_hat_i = s_hat[:, 1].transpose(1, 2).contiguous()  # (B, F, T)
        s_hat_complex = torch.complex(s_hat_r, s_hat_i)

        enhanced = torch.istft(
            s_hat_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            length=out_len
        )
        return enhanced

    def enhance_audio(
        self,
        audio_1ch: torch.Tensor,
        device: Optional[torch.device] = None,
        sample_rate: int = 16000
    ) -> torch.Tensor:
        """
        Full end-to-end inference from monaural input to enhanced audio.
        Uses [B, 2, T, F] tensor format internally.
        Processes long inputs in 2.0s overlapping sub-windows with 50% cross-fade
        to prevent LSTM hidden state saturation and divergence.
        """
        if audio_1ch.dim() == 1:
            audio_1ch = audio_1ch.unsqueeze(0)

        dev = device or next(self.parameters()).device
        audio_1ch = audio_1ch.to(dev)
        batch_size, orig_samples = audio_1ch.shape

        chunk_len = int(sample_rate * 2.0)  # 2.0s = 32000 samples
        hop_len = chunk_len // 2            # 50% overlap = 1.0s = 16000 samples

        # If audio is within single window, process directly
        if orig_samples <= chunk_len:
            return self._enhance_chunk(audio_1ch, dev, orig_samples)

        # Overlapping sub-window processing with Hann window cross-fade
        output_acc = torch.zeros(batch_size, orig_samples, device=dev)
        weight_acc = torch.zeros(batch_size, orig_samples, device=dev)
        hann_win = torch.hann_window(chunk_len, device=dev).unsqueeze(0)

        with torch.no_grad():
            for start in range(0, orig_samples, hop_len):
                end = min(start + chunk_len, orig_samples)
                chunk = audio_1ch[:, start:end]
                actual_len = chunk.size(-1)

                if actual_len < chunk_len:
                    chunk = F.pad(chunk, (0, chunk_len - actual_len), mode='constant', value=0.0)

                enhanced_chunk = self._enhance_chunk(chunk, dev, chunk_len)

                output_acc[:, start:end] += (enhanced_chunk * hann_win)[:, :actual_len]
                weight_acc[:, start:end] += hann_win[:, :actual_len]

        safe_weight = torch.clamp(weight_acc, min=1e-6)
        enhanced = output_acc / safe_weight
        return enhanced
