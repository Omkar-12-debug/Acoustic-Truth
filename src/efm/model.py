import torch
import torch.nn as nn
from typing import List


SCENE_CLASSES: List[str] = [
    "TRANSIT",
    "STREET",
    "OFFICE",
    "CAFE_PUBLIC",
    "QUIET_INDOOR"
]


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) channel attention block."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced_ch = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, reduced_ch, bias=False)
        self.relu = nn.ReLU6(inplace=True)
        self.fc2 = nn.Linear(reduced_ch, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)
        y = self.sigmoid(self.fc2(self.relu(self.fc1(y)))).view(b, c, 1, 1)
        return x * y


class DepthwiseSeparableConvBlock(nn.Module):
    """
    Depthwise-Separable Conv2d Block (Depthwise 3x3 + Pointwise 1x1)
    with Batch Normalization, ReLU6, and Squeeze-and-Excitation attention.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False
        )
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)
        self.se = SEBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn_dw(self.dw(x)))
        x = self.act(self.bn_pw(self.pw(x)))
        x = self.se(x)
        return x


class EventExtractionBlock(nn.Module):
    """
    Event Extraction Block (EEB) using parallel 1D temporal convolutions
    with dilation rates 1, 2, and 4 to capture multi-scale transient acoustic events
    (e.g., car horns, siren pulses, typing clicks, train rail squeal).
    """

    def __init__(self, in_ch: int, out_ch: int = 192):
        super().__init__()
        branch_ch = out_ch // 3
        self.conv_d1 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, dilation=1, padding=1, bias=False)
        self.conv_d2 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, dilation=2, padding=2, bias=False)
        self.conv_d4 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, dilation=4, padding=4, bias=False)
        self.bn = nn.BatchNorm1d(branch_ch * 3)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.conv_d1(x), self.conv_d2(x), self.conv_d4(x)], dim=1)
        return self.act(self.bn(out))


class LightweightEFMClassifier(nn.Module):
    """
    Lightweight Depthwise-Separable Context Classifier (<500K parameters, <1.0 MB unquantized).
    Architecture:
      - Input: (B, 1, 128, T) 128-band log-Mel spectrogram
      - Layer 1: Standard Conv2d (stride 2) + BatchNorm + ReLU6
      - Layers 2-5: Depthwise-Separable Conv Blocks with SE attention
      - Layer 6: Event Extraction Block (EEB) with parallel temporal dilations (1, 2, 4)
      - Output: Global Average Pooling -> Dense Softmax over the 5 scene classes.
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes

        # Layer 1: Standard Conv2d (stride 2) + BatchNorm + ReLU6
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        # Layers 2-5: Depthwise-Separable Conv Blocks with SE
        self.layer2 = DepthwiseSeparableConvBlock(32, 48, stride=2)
        self.layer3 = DepthwiseSeparableConvBlock(48, 64, stride=2)
        self.layer4 = DepthwiseSeparableConvBlock(64, 96, stride=2)
        self.layer5 = DepthwiseSeparableConvBlock(96, 128, stride=1)

        # Pool remaining frequency dimension to collapse into 1D temporal feature stream
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        # Layer 6: Event Extraction Block (EEB)
        self.layer6 = EventExtractionBlock(in_ch=128, out_ch=192)

        # Global Average Pooling & Dense Projection
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        x: Tensor of shape (B, 1, 128, T)
        Returns: logits of shape (B, num_classes)
        """
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.freq_pool(x).squeeze(2)  # (B, 128, T')
        x = self.layer6(x)                 # (B, 192, T')
        x = self.gap(x).squeeze(-1)        # (B, 192)
        logits = self.classifier(x)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax class probabilities."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_size_mb(self) -> float:
        """Unquantized 32-bit float model size in MB."""
        return (self.count_parameters() * 4) / (1024 * 1024)
