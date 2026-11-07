"""
PyTorch Visual Deepfake Detection Architectures.
Supports:
  1. EfficientNet-B0 (Transfer learning + Forensic Artifact Fusion Head)
  2. ResNet50 (Transfer learning + Forensic Artifact Fusion Head)
"""

from typing import Literal, Optional
import torch
import torch.nn as nn
from torchvision import models


FORENSIC_FEATURE_DIM = 8


class DeepfakeEfficientNetB0(nn.Module):
    """
    EfficientNet-B0 backbone fused with an 8-dimensional forensic signal branch
    (ELA mean/std, high-frequency DCT ratio, Laplacian boundary ratio, color channel correlation, etc.).
    """

    def __init__(self, pretrained: bool = False, forensic_dim: int = FORENSIC_FEATURE_DIM, dropout: float = 0.2):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 32),
            nn.SiLU(),
        )

        self.forensic_branch = nn.Sequential(
            nn.LayerNorm(forensic_dim),
            nn.Linear(forensic_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, image_tensor: torch.Tensor, forensic_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        visual_feat = self.visual_proj(self.backbone(image_tensor))
        if forensic_features is None:
            forensic_features = torch.zeros(
                (image_tensor.size(0), FORENSIC_FEATURE_DIM),
                device=image_tensor.device,
                dtype=image_tensor.dtype,
            )
        forensic_emb = self.forensic_branch(forensic_features)
        combined = torch.cat([visual_feat, forensic_emb], dim=1)
        logits = self.classifier(combined)
        return logits.squeeze(-1)


class DeepfakeResNet50(nn.Module):
    """
    ResNet50 backbone fused with an 8-dimensional forensic signal branch.
    """

    def __init__(self, pretrained: bool = False, forensic_dim: int = FORENSIC_FEATURE_DIM, dropout: float = 0.2):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 32),
            nn.SiLU(),
        )

        self.forensic_branch = nn.Sequential(
            nn.LayerNorm(forensic_dim),
            nn.Linear(forensic_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, image_tensor: torch.Tensor, forensic_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        visual_feat = self.visual_proj(self.backbone(image_tensor))
        if forensic_features is None:
            forensic_features = torch.zeros(
                (image_tensor.size(0), FORENSIC_FEATURE_DIM),
                device=image_tensor.device,
                dtype=image_tensor.dtype,
            )
        forensic_emb = self.forensic_branch(forensic_features)
        combined = torch.cat([visual_feat, forensic_emb], dim=1)
        logits = self.classifier(combined)
        return logits.squeeze(-1)


def build_visual_model(
    architecture: Literal["efficientnet_b0", "resnet50"] = "efficientnet_b0",
    pretrained: bool = False,
) -> nn.Module:
    """Factory function for constructing visual deepfake detection models."""
    if architecture == "efficientnet_b0":
        return DeepfakeEfficientNetB0(pretrained=pretrained)
    elif architecture == "resnet50":
        return DeepfakeResNet50(pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported visual architecture: {architecture}")

