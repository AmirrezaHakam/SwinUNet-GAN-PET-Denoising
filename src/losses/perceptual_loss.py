"""
VGG19-based Perceptual Loss for PET Denoising
Extracts features from pre-trained ImageNet VGG19
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List


class VGGPerceptualLoss(nn.Module):
    """
    VGG19-based Perceptual Loss

    Computes feature reconstruction loss using pre-trained VGG19.
    Uses ImageNet weights and extracts features from multiple layers.

    Note: Input images are grayscale (1 channel) but VGG expects RGB (3 channels).
          We replicate the channel dimension: [B, 1, H, W] -> [B, 3, H, W]
    """

    def __init__(
        self,
        feature_layers: List[str] = None,
        weights: str = "IMAGENET1K_V1",
        normalize_input: bool = True,
    ):
        """
        Args:
            feature_layers: List of VGG layer names to extract features from
                           Default: ['relu3_3', 'relu4_3', 'relu5_3']
            weights: VGG19 pre-trained weights
            normalize_input: Whether to normalize inputs to ImageNet stats
        """
        super().__init__()

        # Default feature layers
        if feature_layers is None:
            feature_layers = ["relu3_3", "relu4_3", "relu5_3"]

        self.feature_layers = feature_layers
        self.normalize_input = normalize_input

        # ============================================
        # Load pre-trained VGG19
        # ============================================
        vgg = models.vgg19(weights=weights).features.eval()

        # Freeze all VGG parameters
        for param in vgg.parameters():
            param.requires_grad = False

        # ============================================
        # Map layer names to indices in VGG19.features
        # ============================================
        layer_name_mapping = {
            "relu1_1": 1,
            "relu1_2": 3,
            "relu2_1": 6,
            "relu2_2": 8,
            "relu3_1": 11,
            "relu3_2": 13,
            "relu3_3": 15,
            "relu3_4": 17,
            "relu4_1": 20,
            "relu4_2": 22,
            "relu4_3": 24,
            "relu4_4": 26,
            "relu5_1": 29,
            "relu5_2": 31,
            "relu5_3": 33,
            "relu5_4": 35,
        }

        # Build feature extractor up to max layer
        max_layer_idx = max(layer_name_mapping[name] for name in feature_layers)
        self.feature_extractor = nn.Sequential(
            *list(vgg.children())[: max_layer_idx + 1]
        )

        # Store layer indices for extraction
        self.layer_indices = [layer_name_mapping[name] for name in feature_layers]

        # ImageNet normalization stats
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize input to ImageNet statistics

        Args:
            x: Input tensor (B, 3, H, W) in range [0, 1]

        Returns:
            Normalized tensor
        """
        return (x - self.mean) / self.std

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        Preprocess grayscale image for VGG19

        Args:
            x: Grayscale image (B, 1, H, W) in range [0, 1]

        Returns:
            RGB image (B, 3, H, W) normalized to ImageNet stats
        """
        # Replicate grayscale to RGB: [B, 1, H, W] -> [B, 3, H, W]
        x_rgb = x.repeat(1, 3, 1, 1)

        # Normalize if enabled
        if self.normalize_input:
            x_rgb = self.normalize(x_rgb)

        return x_rgb

    def extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from specified VGG layers

        Args:
            x: Input image (B, 3, H, W)

        Returns:
            List of feature maps from each layer
        """
        features = []

        for idx, layer in enumerate(self.feature_extractor):
            x = layer(x)

            if idx in self.layer_indices:
                features.append(x)

        return features

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        """
        Compute perceptual loss

        Args:
            pred: Predicted image (B, 1, H, W) in range [0, 1]
            target: Target image (B, 1, H, W) in range [0, 1]
            reduction: 'mean' or 'sum'

        Returns:
            Perceptual loss value
        """
        # Preprocess inputs
        pred_rgb = self.preprocess(pred)
        target_rgb = self.preprocess(target)

        # Extract features
        pred_features = self.extract_features(pred_rgb)
        target_features = self.extract_features(target_rgb)

        # Compute L1 loss between features
        loss = 0.0

        for pred_feat, target_feat in zip(pred_features, target_features):
            if reduction == "mean":
                loss += torch.mean(torch.abs(pred_feat - target_feat))
            elif reduction == "sum":
                loss += torch.sum(torch.abs(pred_feat - target_feat))
            else:
                raise ValueError(f"Unknown reduction: {reduction}")

        # Average across layers
        loss = loss / len(self.layer_indices)

        return loss
