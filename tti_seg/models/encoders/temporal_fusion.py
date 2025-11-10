"""
Temporal fusion modules for multi-temporal satellite imagery.

Aggregates features across the temporal dimension:
- Input: [B, T, D, H, W] - Batch, Time, Channels, Height, Width
- Output: [B, D, H, W] - Temporal features aggregated into spatial features

Fusion strategies:
1. Temporal Transformer: Self-attention across time
2. Temporal LSTM: Recurrent processing
3. Temporal Attention: Cross-attention with learnable query
4. Temporal Pooling: Simple mean/max pooling (baseline)
"""

from typing import Optional, Tuple, Literal
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TemporalTransformer(nn.Module):
    """
    Temporal fusion using Transformer.

    Applies self-attention across the temporal dimension to capture
    long-range temporal dependencies.

    Example:
        >>> fusion = TemporalTransformer(embed_dim=768, num_heads=8, num_layers=4)
        >>> x = torch.rand(2, 30, 768, 14, 14)  # [B, T, D, H, W]
        >>> out = fusion(x)  # [B, 768, 14, 14]
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        num_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        max_seq_len: int = 50,
    ):
        """
        Initialize Temporal Transformer.

        Args:
            embed_dim: Feature dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            mlp_ratio: Ratio of MLP hidden dim to embed dim
            dropout: Dropout rate
            use_positional_encoding: Add positional encoding for temporal order
            max_seq_len: Maximum sequence length for positional encoding
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_positional_encoding = use_positional_encoding

        # Positional encoding
        if use_positional_encoding:
            self.pos_encoder = PositionalEncoding(embed_dim, max_len=max_seq_len)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Output projection (reduce temporal dimension)
        self.temporal_aggregation = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.temporal_aggregation, std=0.02)

        logger.info(
            f"Initialized TemporalTransformer: "
            f"dim={embed_dim}, heads={num_heads}, layers={num_layers}"
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [B, T, D, H, W]
            mask: Optional temporal mask [B, T] (True = masked out)

        Returns:
            Aggregated features [B, D, H, W]
        """
        B, T, D, H, W = x.shape

        # Reshape: [B, T, D, H, W] -> [B*H*W, T, D]
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)

        # Expand temporal mask to match [B*H*W, T] if provided
        src_key_padding_mask = None
        if mask is not None:
            if mask.ndim != 2 or mask.shape[0] != B or mask.shape[1] != T:
                raise ValueError("Temporal mask must have shape [B, T]")
            src_key_padding_mask = mask.repeat_interleave(H * W, dim=0)

        # Add positional encoding
        if self.use_positional_encoding:
            x = self.pos_encoder(x)

        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)  # [B*H*W, T, D]

        # Temporal aggregation: weighted average across time
        # Use learnable aggregation token
        agg_token = self.temporal_aggregation.expand(B * H * W, -1, -1)  # [B*H*W, 1, D]

        # Cross-attention: aggregate temporal features
        attn_output = F.scaled_dot_product_attention(
            query=agg_token,  # [B*H*W, 1, D]
            key=x,  # [B*H*W, T, D]
            value=x,  # [B*H*W, T, D]
        )  # [B*H*W, 1, D]

        # Reshape back: [B*H*W, 1, D] -> [B, D, H, W]
        x = attn_output.squeeze(1).reshape(B, H, W, D).permute(0, 3, 1, 2)

        return x


class TemporalLSTM(nn.Module):
    """
    Temporal fusion using LSTM.

    Processes the temporal sequence with LSTM and extracts final hidden state.

    Example:
        >>> fusion = TemporalLSTM(embed_dim=768, hidden_dim=768, num_layers=2)
        >>> x = torch.rand(2, 30, 768, 14, 14)
        >>> out = fusion(x)  # [B, 768, 14, 14]
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.1,
    ):
        """
        Initialize Temporal LSTM.

        Args:
            embed_dim: Input feature dimension
            hidden_dim: LSTM hidden dimension (default: same as embed_dim)
            num_layers: Number of LSTM layers
            bidirectional: Use bidirectional LSTM
            dropout: Dropout rate
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim or embed_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output projection
        lstm_out_dim = self.hidden_dim * (2 if bidirectional else 1)
        if lstm_out_dim != embed_dim:
            self.output_proj = nn.Linear(lstm_out_dim, embed_dim)
        else:
            self.output_proj = nn.Identity()

        logger.info(
            f"Initialized TemporalLSTM: "
            f"dim={embed_dim}, hidden={self.hidden_dim}, "
            f"layers={num_layers}, bidirectional={bidirectional}"
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [B, T, D, H, W]
            mask: Optional temporal mask [B, T] (not used for LSTM)

        Returns:
            Aggregated features [B, D, H, W]
        """
        B, T, D, H, W = x.shape

        # Reshape: [B, T, D, H, W] -> [B*H*W, T, D]
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)

        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: [B*H*W, T, hidden_dim * directions]

        # Use final timestep output
        if self.bidirectional:
            # Concatenate forward and backward final states
            h_forward = h_n[-2]  # [B*H*W, hidden_dim]
            h_backward = h_n[-1]  # [B*H*W, hidden_dim]
            final_hidden = torch.cat([h_forward, h_backward], dim=1)  # [B*H*W, hidden_dim * 2]
        else:
            final_hidden = h_n[-1]  # [B*H*W, hidden_dim]

        # Project to output dimension
        x = self.output_proj(final_hidden)  # [B*H*W, D]

        # Reshape back: [B*H*W, D] -> [B, D, H, W]
        x = x.reshape(B, H, W, D).permute(0, 3, 1, 2)

        return x


class TemporalAttention(nn.Module):
    """
    Temporal fusion using cross-attention.

    Uses a learnable query to attend over temporal features.

    Example:
        >>> fusion = TemporalAttention(embed_dim=768, num_heads=8)
        >>> x = torch.rand(2, 30, 768, 14, 14)
        >>> out = fusion(x)  # [B, 768, 14, 14]
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        max_seq_len: int = 50,
    ):
        """
        Initialize Temporal Attention.

        Args:
            embed_dim: Feature dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_positional_encoding: Add positional encoding
            max_seq_len: Maximum sequence length
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_positional_encoding = use_positional_encoding

        # Positional encoding
        if use_positional_encoding:
            self.pos_encoder = PositionalEncoding(embed_dim, max_len=max_seq_len)

        # Learnable query
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        # Multi-head cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Layer norm
        self.norm = nn.LayerNorm(embed_dim)

        logger.info(
            f"Initialized TemporalAttention: "
            f"dim={embed_dim}, heads={num_heads}"
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [B, T, D, H, W]
            mask: Optional temporal mask [B, T]

        Returns:
            Aggregated features [B, D, H, W]
        """
        B, T, D, H, W = x.shape

        # Reshape: [B, T, D, H, W] -> [B*H*W, T, D]
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)

        # Add positional encoding
        if self.use_positional_encoding:
            x = self.pos_encoder(x)

        # Expand query
        query = self.query.expand(B * H * W, -1, -1)  # [B*H*W, 1, D]

        # Expand temporal mask to match attention batch if provided
        key_padding_mask = None
        if mask is not None:
            if mask.ndim != 2 or mask.shape[0] != B or mask.shape[1] != T:
                raise ValueError("Temporal mask must have shape [B, T]")
            key_padding_mask = mask.repeat_interleave(H * W, dim=0)

        # Cross-attention
        attn_output, attn_weights = self.cross_attn(
            query=query,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
        )  # [B*H*W, 1, D]

        # Norm and squeeze
        x = self.norm(attn_output).squeeze(1)  # [B*H*W, D]

        # Reshape back: [B*H*W, D] -> [B, D, H, W]
        x = x.reshape(B, H, W, D).permute(0, 3, 1, 2)

        return x


class TemporalPooling(nn.Module):
    """
    Simple temporal pooling (mean or max).

    Baseline approach that aggregates temporal features via pooling.

    Example:
        >>> fusion = TemporalPooling(mode="mean")
        >>> x = torch.rand(2, 30, 768, 14, 14)
        >>> out = fusion(x)  # [B, 768, 14, 14]
    """

    def __init__(
        self,
        mode: Literal["mean", "max", "mean+max"] = "mean",
        use_learned_weights: bool = False,
        num_timesteps: Optional[int] = None,
    ):
        """
        Initialize Temporal Pooling.

        Args:
            mode: Pooling mode ("mean", "max", or "mean+max")
            use_learned_weights: Use learned weights for temporal averaging
            num_timesteps: Number of timesteps (required if use_learned_weights=True)
        """
        super().__init__()

        self.mode = mode
        self.use_learned_weights = use_learned_weights

        if use_learned_weights:
            if num_timesteps is None:
                raise ValueError("num_timesteps required when use_learned_weights=True")

            self.temporal_weights = nn.Parameter(torch.ones(1, num_timesteps, 1, 1, 1))

        logger.info(
            f"Initialized TemporalPooling: mode={mode}, "
            f"learned_weights={use_learned_weights}"
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [B, T, D, H, W]
            mask: Optional temporal mask [B, T]

        Returns:
            Aggregated features [B, D, H, W]
        """
        B, T, D, H, W = x.shape

        # Apply mask if provided
        if mask is not None:
            # Expand mask to feature dimensions
            mask_expanded = mask.view(B, T, 1, 1, 1).expand_as(x)
            x = x.masked_fill(mask_expanded, float('-inf') if self.mode == 'max' else 0.0)

        if self.mode == "mean":
            if self.use_learned_weights:
                # Weighted average
                weights = F.softmax(self.temporal_weights, dim=1)
                x = (x * weights).sum(dim=1)
            else:
                # Simple mean
                if mask is not None:
                    # Compute mean only over valid timesteps
                    valid_counts = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
                    x = x.sum(dim=1) / valid_counts.view(B, 1, 1, 1)
                else:
                    x = x.mean(dim=1)

        elif self.mode == "max":
            x, _ = x.max(dim=1)

        elif self.mode == "mean+max":
            # Concatenate mean and max
            x_mean = x.mean(dim=1)
            x_max, _ = x.max(dim=1)
            x = torch.cat([x_mean, x_max], dim=1)  # [B, 2*D, H, W]

        else:
            raise ValueError(f"Unknown pooling mode: {self.mode}")

        return x


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal sequences.

    Adds position information to temporal features using sine/cosine functions.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Initialize positional encoding.

        Args:
            d_model: Feature dimension
            max_len: Maximum sequence length
            dropout: Dropout rate
        """
        super().__init__()

        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor [B, T, D] or [B*H*W, T, D]

        Returns:
            Input with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


import math  # Need to import for PositionalEncoding
