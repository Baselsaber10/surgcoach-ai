from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

RESNET50_EMBEDDING_DIM = 2048


class SurgCoachResNet50(nn.Module):
    """ResNet50 backbone and classification head for frame-level CVS assessment."""

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}.")

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)

        # Retain layers up to global average pooling -> output shape (B, 2048, 1, 1)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding_dim = RESNET50_EMBEDDING_DIM

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.embedding_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 2048-d spatial embeddings for downstream temporal models (LSTM)."""
        pooled = self.feature_extractor(x)
        return torch.flatten(pooled, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw unnormalized logits of shape (B, num_classes)."""
        embeddings = self.extract_features(x)
        return self.classifier(embeddings)