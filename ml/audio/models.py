"""
PyTorch Audio Spoofing / Synthetic Voice Classification Models.
Supports two distinct architectures for experimental comparison:
  1. SpecCNN-2D: 2D Convolutional Neural Network on Log-Mel Spectrograms + Acoustic Feature Fusion
  2. AudioResNet-1D: 1D Residual Temporal Convolutional Network on Spectral Sequences + Acoustic Feature Fusion
"""

from typing import Literal, Optional
import torch
import torch.nn as nn


ACOUSTIC_FEATURE_DIM = 10


class SpecCNN2D(nn.Module):
    """
    2D CNN operating on (B, 1, 64, 251) Log-Mel Spectrograms fused with
    10-D explicit acoustic spoofing indicators.
    """

    def __init__(self, acoustic_dim: int = ACOUSTIC_FEATURE_DIM, dropout: float = 0.3):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.acoustic_branch = nn.Sequential(
            nn.Linear(acoustic_dim, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(96 + 32, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, mel_spec: torch.Tensor, acoustic_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.conv_blocks(mel_spec).flatten(1)
        if acoustic_features is None:
            acoustic_features = torch.zeros(
                (mel_spec.size(0), ACOUSTIC_FEATURE_DIM),
                device=mel_spec.device,
                dtype=mel_spec.dtype,
            )
        ac_emb = self.acoustic_branch(acoustic_features)
        combined = torch.cat([x, ac_emb], dim=1)
        return self.classifier(combined).squeeze(-1)


class ResBlock1D(nn.Module):
    """1D Residual Block for temporal spectral sequence modeling."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class AudioResNet1D(nn.Module):
    """
    1D Residual CNN operating across the 64 frequency bands over 251 time steps,
    fused with the 10-D acoustic spoofing vector.
    """

    def __init__(self, acoustic_dim: int = ACOUSTIC_FEATURE_DIM, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.res1 = ResBlock1D(64)
        self.down = nn.Sequential(
            nn.Conv1d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(96),
            nn.ReLU(),
        )
        self.res2 = ResBlock1D(96)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.acoustic_branch = nn.Sequential(
            nn.Linear(acoustic_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(96 + 32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, mel_spec: torch.Tensor, acoustic_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        # mel_spec has shape (B, 1, 64, T) -> squeeze channel 1 to (B, 64, T)
        seq = mel_spec.squeeze(1)
        x = self.stem(seq)
        x = self.res1(x)
        x = self.down(x)
        x = self.res2(x)
        x = self.pool(x).flatten(1)

        if acoustic_features is None:
            acoustic_features = torch.zeros(
                (mel_spec.size(0), ACOUSTIC_FEATURE_DIM),
                device=mel_spec.device,
                dtype=mel_spec.dtype,
            )
        ac_emb = self.acoustic_branch(acoustic_features)
        combined = torch.cat([x, ac_emb], dim=1)
        return self.classifier(combined).squeeze(-1)


def build_audio_model(
    architecture: Literal["speccnn_2d", "audioresnet_1d"] = "speccnn_2d",
) -> nn.Module:
    """Factory function for constructing synthetic voice detection models."""
    if architecture == "speccnn_2d":
        return SpecCNN2D()
    elif architecture == "audioresnet_1d":
        return AudioResNet1D()
    else:
        raise ValueError(f"Unsupported audio architecture: {architecture}")

