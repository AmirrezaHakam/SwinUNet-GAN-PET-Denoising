"""Swin-UNet: Hybrid Swin-Transformer U-Net for PET image denoising.

Implements a U-Net style encoder-decoder with shifted-window self-attention
blocks and ICNR-initialized PixelShuffle upsampling to avoid checkerboard
artifacts.
"""

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition input tensor into non-overlapping square windows.

    Args:
        x: Input tensor of shape ``(B, H, W, C)``.
        window_size: Spatial size of each local window.

    Returns:
        Windows tensor of shape ``(B * num_windows, window_size, window_size, C)``.
    """
    B, H, W, C = x.shape
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    # (B, nH, ws, nW, ws, C) -> (B, nH, nW, ws, ws, C) -> (B * nH * nW, ws, ws, C)
    x = x.view(B, num_windows_h, window_size, num_windows_w, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = x.view(-1, window_size, window_size, C)
    return windows


def window_reverse(
    windows: torch.Tensor, window_size: int, H: int, W: int
) -> torch.Tensor:
    """Reassemble non-overlapping windows back into a 2D feature map.

    Args:
        windows: Window tensor of shape ``(B * num_windows, window_size, window_size, C)``.
        window_size: Spatial size of each local window.
        H: Target spatial height.
        W: Target spatial width.

    Returns:
        Reconstructed tensor of shape ``(B, H, W, C)``.
    """
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    B = int(windows.shape[0] / (num_windows_h * num_windows_w))
    C = windows.shape[-1]
    # (B * nH * nW, ws, ws, C) -> (B, nH, nW, ws, ws, C) -> (B, H, W, C)
    x = windows.view(B, num_windows_h, num_windows_w, window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, C)
    return x


def create_attention_mask(
    input_resolution: Tuple[int, int], window_size: int, shift_size: int
) -> Optional[torch.Tensor]:
    """
    Generate attention mask for SW-MSA (Shifted Window Multi-head Self-Attention).
    """
    if shift_size == 0:
        return None

    H, W = input_resolution
    img_mask = torch.zeros((1, H, W, 1))
    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )

    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1

    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
        attn_mask == 0, float(0.0)
    )
    return attn_mask


def icnr_init(tensor, upscale_factor=2, initializer=nn.init.kaiming_normal_):
    """
    ICNR initialization for sub-pixel convolution layers.
    Prevents checkerboard artifacts by initializing weights properly.

    Reference: "Checkerboard artifact free sub-pixel convolution"
    https://arxiv.org/abs/1707.02937

    Args:
        tensor: Weight tensor to initialize
        upscale_factor: Upsampling factor (2 for 2x upsampling)
        initializer: Base initialization function
    """
    new_shape = [int(tensor.shape[0] / (upscale_factor**2))] + list(tensor.shape[1:])
    subkernel = torch.zeros(new_shape)
    initializer(subkernel)
    subkernel = subkernel.transpose(0, 1)
    subkernel = subkernel.contiguous().view(subkernel.shape[0], subkernel.shape[1], -1)
    kernel = subkernel.repeat(1, 1, upscale_factor**2)
    transposed_shape = [tensor.shape[1]] + [tensor.shape[0]] + list(tensor.shape[2:])
    kernel = kernel.contiguous().view(transposed_shape)
    kernel = kernel.transpose(0, 1)
    return kernel


# ============================================================================
# CORE BLOCKS
# ============================================================================


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class WindowAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(proj_dropout)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute windowed multi-head self-attention with relative position bias.

        Args:
            x: Windowed token tensor of shape ``(B * nW, N, C)`` where ``N = ws * ws``.
            mask: Optional attention mask of shape ``(nW, N, N)``.

        Returns:
            Output tensor of shape ``(B * nW, N, C)``.
        """
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B_, num_heads, N, N)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_dropout(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)  # (B_, N, C)
        x = self.proj(x)
        x = self.proj_dropout(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=(self.window_size, self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, dropout=dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "Input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# ============================================================================
# LAYERS (MERGING / EXPANDING)
# ============================================================================


class PatchMerging(nn.Module):
    def __init__(
        self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "Input feature has wrong size"

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchExpanding(nn.Module):
    """
    REFACTORED: Artifact-Free Patch Expansion using Pixel Shuffle + Convolution

    Architecture:
        1. Dimension adjustment (dim -> dim/2 via 1x1 conv)
        2. Pixel Shuffle upsampling (2x spatial resolution)
        3. Depthwise separable convolution (feature refinement)
        4. Layer normalization

    This eliminates checkerboard artifacts caused by naive Linear + Rearrange.
    """

    def __init__(
        self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.output_dim = dim // 2

        # Step 1: Pre-expansion dimension reduction (dim -> dim/2 * 4 for pixel shuffle)
        self.pre_conv = nn.Conv2d(dim, self.output_dim * 4, kernel_size=1, bias=False)

        # Step 2: Pixel Shuffle for 2x upsampling (eliminates checkerboard)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)

        # Step 3: Post-expansion refinement (depthwise separable convolution)
        self.depthwise_conv = nn.Conv2d(
            self.output_dim,
            self.output_dim,
            kernel_size=3,
            padding=1,
            groups=self.output_dim,
            bias=False,
        )
        self.pointwise_conv = nn.Conv2d(
            self.output_dim, self.output_dim, kernel_size=1, bias=False
        )

        # Step 4: Activation and normalization
        self.act = nn.GELU()
        self.norm = norm_layer(self.output_dim)

        # ICNR initialization for pre_conv to prevent checkerboard artifacts
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using ICNR to prevent checkerboard artifacts"""
        with torch.no_grad():
            kernel = icnr_init(self.pre_conv.weight, upscale_factor=2)
            self.pre_conv.weight.copy_(kernel)
            nn.init.kaiming_normal_(
                self.depthwise_conv.weight, mode="fan_out", nonlinearity="relu"
            )
            nn.init.kaiming_normal_(
                self.pointwise_conv.weight, mode="fan_out", nonlinearity="relu"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, H*W, C)
        Returns:
            Upsampled tensor (B, 2H*2W, C/2)
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"Input feature size {L} doesn't match resolution {H}x{W}"

        # Reshape to image format (B, C, H, W)
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        # Dimension reduction + Pixel Shuffle upsampling
        x = self.pre_conv(x)  # (B, C/2 * 4, H, W)
        x = self.pixel_shuffle(x)  # (B, C/2, 2H, 2W) - smooth upsampling

        # Feature refinement via depthwise separable convolution
        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)
        x = self.act(x)

        # Reshape back to sequence format
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, 2H, 2W, C/2)
        x = x.view(B, -1, self.output_dim)  # (B, 2H*2W, C/2)

        # Final normalization
        x = self.norm(x)

        return x


class FinalPatchExpanding(nn.Module):
    """
    REFACTORED: Final 4x expansion using cascaded Pixel Shuffle

    Uses two 2x pixel shuffle operations for smooth 4x upsampling.
    """

    def __init__(
        self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim

        # First 2x upsampling: dim -> dim (spatial: H,W -> 2H,2W)
        self.upsample1 = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

        # Second 2x upsampling: dim -> dim (spatial: 2H,2W -> 4H,4W)
        self.upsample2 = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

        self.norm = norm_layer(dim)
        self._init_weights()

    def _init_weights(self):
        """ICNR initialization for both upsampling stages"""
        for module in [self.upsample1, self.upsample2]:
            for layer in module:
                if isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1):
                    if layer.out_channels == layer.in_channels * 4:
                        with torch.no_grad():
                            kernel = icnr_init(layer.weight, upscale_factor=2)
                            layer.weight.copy_(kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, H*W, C)
        Returns:
            4x upsampled tensor (B, 4H*4W, C)
        """
        H, W = self.input_resolution
        B, L, C = x.shape

        # Reshape to image format
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        # Cascaded 2x upsampling (total 4x)
        x = self.upsample1(x)  # (B, C, 2H, 2W)
        x = self.upsample2(x)  # (B, C, 4H, 4W)

        # Reshape back to sequence format
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, -1, C)

        # Final normalization
        x = self.norm(x)

        return x


class BasicLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        downsample: Optional[Callable] = None,
        use_checkpoint: bool = False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.window_size = window_size

        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        if window_size // 2 > 0:
            self.attn_mask = create_attention_mask(
                input_resolution, window_size, window_size // 2
            )
        else:
            self.attn_mask = None

        if downsample is not None:
            self.downsample = downsample(
                input_resolution=input_resolution, dim=dim, norm_layer=norm_layer
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_mask = self.attn_mask.to(x.device) if self.attn_mask is not None else None

        for i, blk in enumerate(self.blocks):
            block_attn_mask = attn_mask if (i % 2 == 1) else None
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, block_attn_mask)
            else:
                x = blk(x, block_attn_mask)

        x_skip = x
        if self.downsample is not None:
            x = self.downsample(x)

        return x, x_skip


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(
        self, img_size=224, patch_size=4, in_channels=1, embed_dim=96, norm_layer=None
    ):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]

        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


# ============================================================================
# MAIN ARCHITECTURE
# ============================================================================


class SwinUNet(nn.Module):
    """
    Swin Transformer-based U-Net for PET image denoising
    Phase 3 - Refactored with Checkerboard Artifact Fix

    Key improvements:
        - Replaced Linear + Rearrange with Pixel Shuffle + Convolution
        - ICNR weight initialization
        - Depthwise separable convolution for feature refinement
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_channels: int = 1,
        num_classes: int = 1,
        embed_dim: int = 96,
        depths: List[int] = [2, 2, 2, 2],
        decoder_depths: List[int] = [2, 2, 2],
        num_heads: List[int] = [3, 6, 12, 24],
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer=nn.LayerNorm,
        **kwargs,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = True
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)

        # Encoder layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                dropout=drop_rate,
                attn_dropout=attn_drop_rate,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                norm_layer=norm_layer,
            )
            self.layers.append(layer)

        # Decoder layers (REFACTORED with new PatchExpanding)
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()

        for i_layer in range(self.num_layers - 1):
            # Upsampling layer (NEW IMPLEMENTATION)
            upsample_layer = PatchExpanding(
                input_resolution=(
                    patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                    patches_resolution[1] // (2 ** (self.num_layers - 1 - i_layer)),
                ),
                dim=int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                norm_layer=norm_layer,
            )

            # Concatenation dimension reduction
            current_dim = int(embed_dim * 2 ** (self.num_layers - 1 - i_layer))
            concat_linear = nn.Linear(current_dim, current_dim // 2)

            # Decoder transformer block
            layer_up = BasicLayer(
                dim=int(embed_dim * 2 ** (self.num_layers - 2 - i_layer)),
                input_resolution=(
                    patches_resolution[0] // (2 ** (self.num_layers - 2 - i_layer)),
                    patches_resolution[1] // (2 ** (self.num_layers - 2 - i_layer)),
                ),
                depth=decoder_depths[i_layer],
                num_heads=num_heads[self.num_layers - 2 - i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                dropout=drop_rate,
                attn_dropout=attn_drop_rate,
                downsample=None,
                norm_layer=norm_layer,
            )

            self.layers_up.append(
                nn.ModuleList([upsample_layer, concat_linear, layer_up])
            )

        # Final reconstruction layers
        self.norm = norm_layer(embed_dim)
        self.final_expand = FinalPatchExpanding(
            input_resolution=patches_resolution, dim=embed_dim, norm_layer=norm_layer
        )
        self.final_conv = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

        # Initialize final conv with small weights for stability
        nn.init.xavier_uniform_(self.final_conv.weight, gain=0.01)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, x):
        """
        Forward pass with artifact-free upsampling

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Output tensor (B, num_classes, H, W)
        """
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        # Encoder path with skip connections
        x_downsample = []
        for layer in self.layers:
            x, x_skip = layer(x)
            x_downsample.append(x_skip)

        # Decoder path with REFACTORED upsampling
        for i, layer_modules in enumerate(self.layers_up):
            upsample_layer = layer_modules[0]  # NEW PatchExpanding
            concat_linear = layer_modules[1]
            basic_layer = layer_modules[2]

            # Upsample current features (artifact-free)
            x = upsample_layer(x)

            # Skip connection concatenation
            skip = x_downsample[-(i + 2)]
            x = torch.cat([x, skip], dim=-1)
            x = concat_linear(x)

            # Decoder transformer processing
            x, _ = basic_layer(x)

        # Final reconstruction
        x = self.norm(x)
        x = self.final_expand(x)  # (B, 16 * H_p * W_p, embed_dim)

        # Reshape and apply final convolution -> (B, num_classes, H, W)
        H_final, W_final = (
            self.patches_resolution[0] * 4,
            self.patches_resolution[1] * 4,
        )
        x = x.reshape(B, H_final, W_final, self.embed_dim)  # (B, H, W, C)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        x = self.final_conv(x)  # (B, num_classes, H, W)

        return x
