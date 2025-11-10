"""
SAR Spectral Adapter Module

Adapts Sentinel-1 SAR data for fusion with Sentinel-2 optical data.

Sentinel-1 SAR bands:
- VV: Vertical transmit, Vertical receive
- VH: Vertical transmit, Horizontal receive

Adaptation strategies:
1. Spectral projection: Project SAR features to optical-like space
2. Channel alignment: Match dimensions for fusion
3. Feature normalization: Handle different value ranges

Reference:
- "Multi-modal Fusion Transformer for Remote Sensing Image Classification" (2022)
- "Cross-modal Learning for Multi-spectral Aerial Image Classification" (2021)
"""

from typing import Optional, Literal
import torch
import torch.nn as nn


class SARSpectralAdapter(nn.Module):
    """
    Adapter module to transform SAR features into optical-compatible space.

    Handles the domain gap between SAR (microwave) and optical (visible/NIR) data.

    Architecture:
    - Input: SAR features [B, T, C_sar, H, W] (C_sar = 2: VV, VH)
    - Spectral projection: 1×1 conv to match optical channels
    - Feature enhancement: Residual blocks for SAR-specific patterns
    - Output: Adapted features [B, T, C_opt, H, W]

    Example:
        >>> adapter = SARSpectralAdapter(
        ...     sar_channels=2,
        ...     optical_channels=10,
        ...     hidden_dim=64,
        ... )
        >>> sar = torch.rand(2, 5, 2, 224, 224)  # [B, T, C, H, W]
        >>> adapted = adapter(sar)
        >>> adapted.shape  # torch.Size([2, 5, 10, 224, 224])
    """

    def __init__(
        self,
        sar_channels: int = 2,  # VV, VH
        optical_channels: int = 10,  # Sentinel-2
        hidden_dim: int = 64,
        num_residual_blocks: int = 2,
        use_attention: bool = True,
        normalization: Literal["batch", "instance", "layer"] = "instance",
    ):
        """
        Initialize SAR spectral adapter.

        Args:
            sar_channels: Number of SAR input channels (default: 2)
            optical_channels: Number of optical output channels (default: 10)
            hidden_dim: Hidden dimension for processing
            num_residual_blocks: Number of residual blocks
            use_attention: Use channel attention for feature refinement
            normalization: Type of normalization ("batch", "instance", "layer")
        """
        super().__init__()

        self.sar_channels = sar_channels
        self.optical_channels = optical_channels
        self.hidden_dim = hidden_dim
        self.use_attention = use_attention

        # Initial projection: SAR → hidden space
        self.input_proj = nn.Sequential(
            nn.Conv2d(sar_channels, hidden_dim, kernel_size=3, padding=1),
            self._get_norm_layer(hidden_dim, normalization),
            nn.ReLU(inplace=True),
        )

        # Residual processing blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, normalization)
            for _ in range(num_residual_blocks)
        ])

        # Channel attention (optional)
        if use_attention:
            self.channel_attention = ChannelAttention(hidden_dim)

        # Output projection: hidden → optical channels
        self.output_proj = nn.Conv2d(
            hidden_dim,
            optical_channels,
            kernel_size=1,
        )

    def _get_norm_layer(self, num_features: int, norm_type: str):
        """Get normalization layer."""
        if norm_type == "batch":
            return nn.BatchNorm2d(num_features)
        elif norm_type == "instance":
            return nn.InstanceNorm2d(num_features)
        elif norm_type == "layer":
            return nn.GroupNorm(1, num_features)  # Layer norm for 2D
        else:
            raise ValueError(f"Unknown normalization: {norm_type}")

    def forward(self, sar: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through SAR adapter.

        Args:
            sar: SAR input [B, T, C_sar, H, W] or [B, C_sar, H, W]

        Returns:
            Adapted features [B, T, C_opt, H, W] or [B, C_opt, H, W]
        """
        # Handle temporal dimension
        has_temporal = sar.ndim == 5
        if has_temporal:
            B, T, C, H, W = sar.shape
            sar = sar.reshape(B * T, C, H, W)

        # Input projection
        x = self.input_proj(sar)

        # Residual processing
        for block in self.residual_blocks:
            x = block(x)

        # Channel attention
        if self.use_attention:
            x = self.channel_attention(x)

        # Output projection
        x = self.output_proj(x)

        # Restore temporal dimension
        if has_temporal:
            x = x.reshape(B, T, self.optical_channels, H, W)

        return x


class ResidualBlock(nn.Module):
    """Residual block for SAR feature processing."""

    def __init__(self, dim: int, norm_type: str = "instance"):
        super().__init__()

        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm1 = self._get_norm(dim, norm_type)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm2 = self._get_norm(dim, norm_type)

    def _get_norm(self, dim: int, norm_type: str):
        if norm_type == "batch":
            return nn.BatchNorm2d(dim)
        elif norm_type == "instance":
            return nn.InstanceNorm2d(dim)
        else:
            return nn.GroupNorm(1, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x + residual
        x = self.relu(x)
        return x


class ChannelAttention(nn.Module):
    """Channel attention module for feature refinement."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Average and max pooling
        avg_out = self.avg_pool(x).view(B, C)
        max_out = self.max_pool(x).view(B, C)

        # Channel attention
        avg_out = self.fc(avg_out)
        max_out = self.fc(max_out)

        # Combine and apply
        attention = self.sigmoid(avg_out + max_out).view(B, C, 1, 1)

        return x * attention


class MultiModalFusion(nn.Module):
    """
    Multi-modal fusion module for SAR + Optical data.

    Fusion strategies:
    - early: Concatenate raw features, then process
    - late: Process separately, then fuse
    - hybrid: Intermediate fusion at multiple scales

    Example:
        >>> fusion = MultiModalFusion(
        ...     sar_channels=2,
        ...     optical_channels=10,
        ...     fusion_strategy="late",
        ... )
        >>> sar = torch.rand(2, 5, 2, 224, 224)
        >>> optical = torch.rand(2, 5, 10, 224, 224)
        >>> fused = fusion(sar, optical)
    """

    def __init__(
        self,
        sar_channels: int = 2,
        optical_channels: int = 10,
        hidden_dim: int = 64,
        fusion_strategy: Literal["early", "late", "hybrid"] = "late",
        fusion_method: Literal["concat", "add", "attention"] = "attention",
    ):
        """
        Initialize multi-modal fusion.

        Args:
            sar_channels: Number of SAR channels
            optical_channels: Number of optical channels
            hidden_dim: Hidden dimension for fusion
            fusion_strategy: When to fuse ("early", "late", "hybrid")
            fusion_method: How to fuse ("concat", "add", "attention")
        """
        super().__init__()

        self.fusion_strategy = fusion_strategy
        self.fusion_method = fusion_method

        if fusion_strategy == "early":
            # Early fusion: Concatenate then process
            self.fusion = nn.Sequential(
                nn.Conv2d(
                    sar_channels + optical_channels,
                    hidden_dim,
                    kernel_size=3,
                    padding=1,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, optical_channels, kernel_size=1),
            )

        elif fusion_strategy == "late":
            # Late fusion: Process separately, then fuse
            self.sar_adapter = SARSpectralAdapter(
                sar_channels=sar_channels,
                optical_channels=optical_channels,
                hidden_dim=hidden_dim,
            )

            if fusion_method == "concat":
                self.fuser = nn.Sequential(
                    nn.Conv2d(
                        optical_channels * 2,
                        hidden_dim,
                        kernel_size=1,
                    ),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hidden_dim, optical_channels, kernel_size=1),
                )
            elif fusion_method == "attention":
                self.fuser = CrossModalAttention(optical_channels)
            else:  # add
                self.fuser = None

        elif fusion_strategy == "hybrid":
            # Hybrid: Multi-scale fusion
            self.sar_adapter = SARSpectralAdapter(
                sar_channels=sar_channels,
                optical_channels=optical_channels,
                hidden_dim=hidden_dim,
            )
            self.scale_fusers = nn.ModuleList([
                CrossModalAttention(optical_channels)
                for _ in range(3)  # Multi-scale
            ])

    def forward(
        self,
        sar: torch.Tensor,
        optical: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse SAR and optical features.

        Args:
            sar: SAR features [B, T, C_sar, H, W]
            optical: Optical features [B, T, C_opt, H, W]

        Returns:
            Fused features [B, T, C_opt, H, W]
        """
        if self.fusion_strategy == "early":
            # Concatenate and process
            has_temporal = sar.ndim == 5
            if has_temporal:
                B, T, C_s, H, W = sar.shape
                _, _, C_o, _, _ = optical.shape
                sar = sar.reshape(B * T, C_s, H, W)
                optical = optical.reshape(B * T, C_o, H, W)

            x = torch.cat([sar, optical], dim=1)
            x = self.fusion(x)

            if has_temporal:
                x = x.reshape(B, T, -1, H, W)

            return x

        elif self.fusion_strategy == "late":
            # Adapt SAR to optical space
            sar_adapted = self.sar_adapter(sar)

            # Fuse
            if self.fusion_method == "add":
                return sar_adapted + optical
            elif self.fusion_method == "concat":
                has_temporal = sar.ndim == 5
                if has_temporal:
                    B, T = sar.shape[:2]
                    sar_adapted = sar_adapted.reshape(B * T, *sar_adapted.shape[2:])
                    optical = optical.reshape(B * T, *optical.shape[2:])

                x = torch.cat([sar_adapted, optical], dim=1)
                x = self.fuser(x)

                if has_temporal:
                    x = x.reshape(B, T, *x.shape[1:])

                return x
            else:  # attention
                return self.fuser(sar_adapted, optical)

        else:  # hybrid
            # Multi-scale fusion (simplified for now)
            sar_adapted = self.sar_adapter(sar)
            return self.scale_fusers[0](sar_adapted, optical)


class CrossModalAttention(nn.Module):
    """Cross-modal attention for SAR-Optical fusion."""

    def __init__(self, channels: int):
        super().__init__()

        self.query = nn.Conv2d(channels, channels, kernel_size=1)
        self.key = nn.Conv2d(channels, channels, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply cross-modal attention.

        Args:
            x1: First modality [B, C, H, W] or [B, T, C, H, W]
            x2: Second modality [B, C, H, W] or [B, T, C, H, W]

        Returns:
            Fused features [B, C, H, W] or [B, T, C, H, W]
        """
        has_temporal = x1.ndim == 5
        if has_temporal:
            B, T = x1.shape[:2]
            x1 = x1.reshape(B * T, *x1.shape[2:])
            x2 = x2.reshape(B * T, *x2.shape[2:])

        B, C, H, W = x1.shape

        # Compute attention
        q = self.query(x1).view(B, C, -1)  # [B, C, H*W]
        k = self.key(x2).view(B, C, -1)    # [B, C, H*W]
        v = self.value(x2).view(B, C, -1)  # [B, C, H*W]

        attention = torch.softmax(
            torch.bmm(q.transpose(1, 2), k) / (C ** 0.5),
            dim=-1,
        )  # [B, H*W, H*W]

        out = torch.bmm(v, attention.transpose(1, 2))  # [B, C, H*W]
        out = out.view(B, C, H, W)

        # Residual connection
        out = self.gamma * out + x1

        if has_temporal:
            out = out.reshape(B, T, C, H, W)

        return out
