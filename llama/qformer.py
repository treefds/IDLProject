# Copyright (c) Meta Platforms, Inc. and affiliates.
# Q-Former module for audio-text alignment (inspired by BLIP-2)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class QFormerAttention(nn.Module):
    """Multi-head attention for Q-Former."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attention_mask=None):
        batch_size = query.size(0)

        # Project and reshape
        q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Output
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)
        out = self.out_proj(out)

        return out


class QFormerLayer(nn.Module):
    """Single Q-Former layer with self-attention, cross-attention, and FFN."""

    def __init__(self, hidden_size: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()

        # Self-attention (queries attend to each other)
        self.self_attn = QFormerAttention(hidden_size, num_heads, dropout)
        self.self_attn_norm = nn.LayerNorm(hidden_size)

        # Cross-attention (queries attend to audio features)
        self.cross_attn = QFormerAttention(hidden_size, num_heads, dropout)
        self.cross_attn_norm = nn.LayerNorm(hidden_size)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_size),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

    def forward(self, queries, audio_features, audio_mask=None):
        # Self-attention
        residual = queries
        queries = self.self_attn_norm(queries)
        queries = residual + self.self_attn(queries, queries, queries)

        # Cross-attention
        residual = queries
        queries = self.cross_attn_norm(queries)
        queries = residual + self.cross_attn(queries, audio_features, audio_features, audio_mask)

        # FFN
        residual = queries
        queries = self.ffn_norm(queries)
        queries = residual + self.ffn(queries)

        return queries


class QFormer(nn.Module):
    """
    Q-Former for audio-to-LLM alignment.
    Uses learnable query tokens to extract fixed-length representations from variable-length audio.
    """

    def __init__(
        self,
        audio_dim: int = 768,          # WavLM hidden size
        hidden_size: int = 768,         # Q-Former hidden size
        output_dim: int = 3072,         # LLM hidden size
        num_query_tokens: int = 32,     # Number of learnable queries
        num_layers: int = 6,            # Number of Q-Former layers
        num_heads: int = 12,            # Number of attention heads
        ffn_dim: int = 3072,            # FFN intermediate size
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_query_tokens = num_query_tokens
        self.hidden_size = hidden_size

        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, hidden_size))
        nn.init.normal_(self.query_tokens, std=0.02)

        # Project audio features to Q-Former hidden size
        self.audio_proj = nn.Linear(audio_dim, hidden_size)

        # Q-Former layers
        self.layers = nn.ModuleList([
            QFormerLayer(hidden_size, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_size)

        # Project to LLM dimension
        self.output_proj = nn.Linear(hidden_size, output_dim)

        print(f"Q-Former initialized:")
        print(f"  Query tokens: {num_query_tokens}")
        print(f"  Layers: {num_layers}")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Output dim: {output_dim}")

    def forward(self, audio_features: torch.Tensor, audio_mask: torch.Tensor = None):
        """
        Args:
            audio_features: [batch, audio_seq_len, audio_dim] from WavLM
            audio_mask: [batch, audio_seq_len] optional mask

        Returns:
            [batch, num_query_tokens, output_dim] - fixed-length representation
        """
        batch_size = audio_features.size(0)

        # Project audio features
        audio_features = self.audio_proj(audio_features)

        # Expand query tokens for batch
        queries = self.query_tokens.expand(batch_size, -1, -1)

        # Prepare attention mask if provided
        attn_mask = None
        if audio_mask is not None:
            # [batch, 1, 1, audio_seq_len]
            attn_mask = (1.0 - audio_mask.unsqueeze(1).unsqueeze(2)) * -10000.0

        # Pass through Q-Former layers
        for layer in self.layers:
            queries = layer(queries, audio_features, attn_mask)

        # Final norm and projection
        queries = self.final_norm(queries)
        output = self.output_proj(queries)

        return output
