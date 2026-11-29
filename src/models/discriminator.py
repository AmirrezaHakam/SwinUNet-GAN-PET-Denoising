"""
PatchGAN Discriminator for PET Denoising
Spectral Normalization for training stability
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator with Spectral Normalization

    Architecture:
        - Input: (B, 1, 256, 256)
        - Output: (B, 1, 30, 30) patch validity map

    Features:
        - Spectral normalization for Lipschitz constraint
        - Leaky ReLU activation
        - No batch normalization (as per spectral norm best practices)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        num_layers: int = 3,
        use_spectral_norm: bool = True,
    ):
        """
        Args:
            in_channels: Number of input channels (1 for PET)
            base_channels: Base number of filters
            num_layers: Number of downsampling layers
            use_spectral_norm: Whether to apply spectral normalization
        """
        super().__init__()

        self.use_spectral_norm = use_spectral_norm

        # ============================================
        # Build discriminator layers
        # ============================================
        layers = []

        # Initial conv: C -> 64
        layers.append(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1)
        )
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        # Intermediate layers with progressive channel increase
        in_ch = base_channels
        for i in range(num_layers):
            out_ch = min(base_channels * (2 ** (i + 1)), 512)

            conv = nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=4,
                stride=2 if i < num_layers - 1 else 1,  # Last layer: stride=1
                padding=1,
            )

            # Apply spectral norm if enabled
            if use_spectral_norm:
                conv = spectral_norm(conv)

            layers.append(conv)
            layers.append(nn.LeakyReLU(0.2, inplace=True))

            in_ch = out_ch

        # Final conv: -> 1 channel (validity map)
        final_conv = nn.Conv2d(in_ch, 1, kernel_size=4, stride=1, padding=1)

        if use_spectral_norm:
            final_conv = spectral_norm(final_conv)

        layers.append(final_conv)

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input image (B, 1, 256, 256)

        Returns:
            Patch validity map (B, 1, H, W) where H, W depend on architecture
        """
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale Discriminator (Optional Enhancement)

    Evaluates images at multiple resolutions for better gradient flow
    """

    def __init__(
        self, in_channels: int = 1, num_discriminators: int = 2, base_channels: int = 64
    ):
        """
        Args:
            in_channels: Number of input channels
            num_discriminators: Number of discriminators at different scales
            base_channels: Base number of filters
        """
        super().__init__()

        self.discriminators = nn.ModuleList(
            [
                PatchGANDiscriminator(
                    in_channels=in_channels,
                    base_channels=base_channels,
                    use_spectral_norm=True,
                )
                for _ in range(num_discriminators)
            ]
        )

        # Downsampling for multi-scale
        self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> list:
        """
        Args:
            x: Input image (B, 1, 256, 256)

        Returns:
            List of outputs from each discriminator scale
        """
        outputs = []

        for i, disc in enumerate(self.discriminators):
            if i > 0:
                x = self.downsample(x)

            outputs.append(disc(x))

        return outputs
