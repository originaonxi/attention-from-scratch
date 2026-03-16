"""
Scaled Dot-Product Attention and Multi-Head Attention.

Implements the core attention mechanism from:
"Attention Is All You Need" (Vaswani et al., 2017)

Notation follows the paper:
    d_model = model embedding dimension (512 in paper)
    d_k     = key/query dimension per head (64 in paper)
    d_v     = value dimension per head (64 in paper)
    h       = number of attention heads (8 in paper)
    T       = sequence length (source or target)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ScaledDotProductAttention(nn.Module):
    """
    Computes: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Why scale by sqrt(d_k)?
    For large d_k, the dot products grow in magnitude, pushing softmax
    into regions with extremely small gradients. Scaling counteracts this
    by keeping the variance of the dot products roughly 1, regardless of d_k.
    (Section 3.2.1 of the paper.)
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        Q: Tensor,  # (batch, h, T_q, d_k)
        K: Tensor,  # (batch, h, T_k, d_k)
        V: Tensor,  # (batch, h, T_k, d_v)
        mask: Tensor | None = None,  # (batch, 1, T_q, T_k) or broadcastable
    ) -> tuple[Tensor, Tensor]:
        """
        Returns:
            output:  (batch, h, T_q, d_v)  — weighted combination of values
            weights: (batch, h, T_q, T_k)  — attention weights (for inspection)
        """
        d_k = Q.size(-1)

        # QK^T / sqrt(d_k)  →  (batch, h, T_q, T_k)
        # Each query attends to every key; the score measures compatibility.
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask BEFORE softmax so masked positions get zero probability.
        # We use -inf (not a small number) because softmax(−inf) = 0 exactly.
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over the key dimension: each query's attention sums to 1.
        weights = F.softmax(scores, dim=-1)  # (batch, h, T_q, T_k)

        # Dropout on attention weights (not on scores) — per the paper,
        # this regularizes which positions a query can attend to.
        weights = self.dropout(weights)

        # Weighted sum of values: high-attention keys contribute more.
        output = torch.matmul(weights, V)  # (batch, h, T_q, d_v)

        return output, weights


class MultiHeadAttention(nn.Module):
    """
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O

    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    Why multiple heads?
    A single attention head can only focus on one type of relationship
    (e.g., syntactic adjacency). Multiple heads let the model jointly
    attend to information from different representation subspaces at
    different positions. (Section 3.2.2.)

    The key insight: we DON'T run h separate attention operations.
    Instead we project once with a big matrix, reshape into h heads,
    run attention in parallel (batched matmul), then concatenate.
    This is mathematically identical but much faster on GPUs.
    """

    def __init__(
        self,
        d_model: int,  # total model dimension
        num_heads: int,  # h in the paper
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.h = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # Learned projections: W^Q, W^K, W^V each (d_model, d_model)
        # Conceptually these are h separate (d_model, d_k) matrices
        # packed into one big matrix for efficiency.
        self.W_Q = nn.Linear(d_model, d_model)  # projects to all heads at once
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # Output projection W^O: (d_model, d_model)
        # Recombines the h heads' outputs into a single representation.
        self.W_O = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(
        self,
        query: Tensor,  # (batch, T_q, d_model)
        key: Tensor,    # (batch, T_k, d_model)
        value: Tensor,  # (batch, T_k, d_model)
        mask: Tensor | None = None,
    ) -> Tensor:
        """
        For self-attention: query = key = value (same input).
        For cross-attention: query is from decoder, key/value from encoder.

        Returns: (batch, T_q, d_model)
        """
        batch_size = query.size(0)

        # Step 1: Linear projections
        # (batch, T, d_model) → (batch, T, d_model)
        Q = self.W_Q(query)
        K = self.W_K(key)
        V = self.W_V(value)

        # Step 2: Split into h heads by reshaping
        # (batch, T, d_model) → (batch, T, h, d_k) → (batch, h, T, d_k)
        # The transpose puts the head dimension before sequence length
        # so that batched matmul operates independently per head.
        Q = Q.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)

        # Step 3: Apply attention across all heads in parallel
        # (batch, h, T_q, d_k) → (batch, h, T_q, d_v)
        attn_output, self.attn_weights = self.attention(Q, K, V, mask=mask)

        # Step 4: Concatenate heads
        # (batch, h, T_q, d_k) → (batch, T_q, h, d_k) → (batch, T_q, d_model)
        # .contiguous() needed because transpose makes memory non-contiguous,
        # and .view() requires contiguous memory.
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )

        # Step 5: Final linear projection W^O
        # This is where the model learns how to combine information
        # from different heads into a unified representation.
        output = self.W_O(attn_output)  # (batch, T_q, d_model)

        return output


def create_causal_mask(size: int, device: torch.device | None = None) -> Tensor:
    """
    Creates an upper-triangular causal mask for autoregressive models.

    Position i can attend to positions [0, ..., i] but NOT [i+1, ...].
    This prevents information leakage from future tokens during training.

    Returns: (1, 1, size, size) — broadcastable over batch and head dims.
    """
    # torch.tril gives the lower triangle (including diagonal) = allowed positions
    mask = torch.tril(torch.ones(size, size, device=device)).unsqueeze(0).unsqueeze(0)
    return mask  # 1 = attend, 0 = block
