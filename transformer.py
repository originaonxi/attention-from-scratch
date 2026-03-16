"""
Transformer building blocks from "Attention Is All You Need" (Vaswani et al., 2017).

This file builds up from primitives to a full decoder-only language model:
    PositionalEncoding → FeedForward → TransformerEncoderLayer → TransformerEncoder → TransformerLM

We use a decoder-only (GPT-style) architecture for the language model because:
1. It's simpler — no encoder-decoder cross-attention needed.
2. It's what most modern LLMs use (GPT, LLaMA, Claude).
3. The causal mask makes it naturally autoregressive.

The attention mechanism itself is identical to the paper — only the
overall architecture is simplified to decoder-only.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch import Tensor

from attention import MultiHeadAttention, create_causal_mask


class PositionalEncoding(nn.Module):
    """
    Injects position information via sinusoidal functions (Section 3.5).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Why sinusoidal?
    - No learned parameters — works for any sequence length at inference.
    - PE(pos+k) can be represented as a linear function of PE(pos),
      so the model can learn to attend to relative positions.
    - Each dimension oscillates at a different frequency, giving the model
      a rich set of timing signals from fine-grained (high freq) to
      coarse-grained (low freq).
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Precompute the full positional encoding table: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # Compute the division term in log-space for numerical stability:
        # 10000^(2i/d_model) = exp(2i * ln(10000) / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices

        # Register as buffer (not a parameter) — it's constant, not learned.
        # Shape: (1, max_len, d_model) for easy broadcasting over batch dim.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (batch, T, d_model) — token embeddings

        Returns: (batch, T, d_model) — embeddings + positional encoding
        """
        # Slice pe to match the actual sequence length T.
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (Section 3.3).

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

    Two linear transformations with a ReLU in between.
    Applied identically to each position — it's the same MLP at every
    timestep, which is why it's "position-wise."

    Why d_ff = 4 * d_model?
    The inner layer is wider to give the network more capacity to
    transform representations. This ratio (4x) was found empirically.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)   # expand
        self.linear2 = nn.Linear(d_ff, d_model)    # project back
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: Tensor) -> Tensor:
        # (batch, T, d_model) → (batch, T, d_ff) → (batch, T, d_model)
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """
    One layer of the Transformer (Section 3.1, Figure 1 right side).

    Each layer has two sub-layers:
    1. Multi-head self-attention
    2. Position-wise feed-forward network

    Both use residual connections and layer normalization:
        output = LayerNorm(x + Sublayer(x))

    Why residual connections?
    They allow gradients to flow directly through the network,
    making it possible to train very deep models (6+ layers).
    Without them, deep transformers don't converge.

    Why LayerNorm (not BatchNorm)?
    LayerNorm normalizes across the feature dimension (per token),
    not across the batch. This makes it invariant to batch size
    and works naturally with variable-length sequences.

    We use Pre-LN (norm before sublayer) instead of Post-LN (norm after).
    Pre-LN is more stable during training and is what modern transformers use.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x:    (batch, T, d_model)
            mask: (1, 1, T, T) causal mask

        Returns: (batch, T, d_model)
        """
        # Sub-layer 1: Multi-head self-attention with residual + norm
        # Pre-LN: normalize first, then attend, then add residual.
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, mask=mask)  # self-attention: Q=K=V
        x = self.dropout1(x)
        x = residual + x

        # Sub-layer 2: Feed-forward with residual + norm
        residual = x
        x = self.norm2(x)
        x = self.feed_forward(x)
        x = self.dropout2(x)
        x = residual + x

        return x


class TransformerEncoder(nn.Module):
    """
    Stack of N identical TransformerEncoderLayers.

    The paper uses N=6. Each layer refines the representation:
    early layers capture local patterns (syntax), later layers
    capture global patterns (semantics, long-range dependencies).
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        # Final layer norm (Pre-LN convention needs a trailing norm)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x:    (batch, T, d_model)
            mask: (1, 1, T, T)

        Returns: (batch, T, d_model)
        """
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)


class TransformerLM(nn.Module):
    """
    A decoder-only Transformer language model.

    Architecture:
        Token Embedding → Positional Encoding → N × TransformerLayer → Linear → logits

    The linear head projects from d_model to vocab_size, producing
    unnormalized log-probabilities (logits) for the next token.

    Weight tying: the embedding and output projection share weights.
    This reduces parameters and works because semantically similar tokens
    should have similar embeddings AND similar output distributions.
    (Press & Wolf, 2017 — "Using the Output Embedding to Improve Language Models")
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        d_ff: int = 512,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding: integer token → d_model vector
        # Scaled by sqrt(d_model) per Section 3.4 of the paper.
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.transformer = TransformerEncoder(num_layers, d_model, num_heads, d_ff, dropout)

        # Language model head: project to vocabulary logits
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Weight tying between embedding and output projection
        self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization — helps with training stability."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (batch, T) — integer token indices

        Returns: (batch, T, vocab_size) — logits for next-token prediction
        """
        T = x.size(1)
        mask = create_causal_mask(T, device=x.device)  # (1, 1, T, T)

        # Embedding + scale + positional encoding
        # The sqrt(d_model) scaling ensures that the embedding magnitudes
        # are comparable to the positional encoding magnitudes.
        x = self.embedding(x) * math.sqrt(self.d_model)  # (batch, T, d_model)
        x = self.pos_encoding(x)

        # N transformer layers with causal masking
        x = self.transformer(x, mask=mask)  # (batch, T, d_model)

        # Project to vocabulary
        logits = self.lm_head(x)  # (batch, T, vocab_size)

        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt: Tensor,    # (1, T) — seed token indices
        max_new_tokens: int = 200,
        temperature: float = 0.8,
    ) -> Tensor:
        """
        Autoregressive generation: predict one token at a time, append, repeat.

        Temperature controls randomness:
            - T→0: greedy (always pick most likely)
            - T=1: sample from the model's distribution
            - T>1: more random / creative
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to max sequence length the model can handle
            x_cond = prompt[:, -self.pos_encoding.pe.size(1) :]

            logits = self(x_cond)                        # (1, T, vocab_size)
            logits = logits[:, -1, :] / temperature      # last position only
            probs = torch.softmax(logits, dim=-1)        # (1, vocab_size)
            next_token = torch.multinomial(probs, 1)     # (1, 1)
            prompt = torch.cat([prompt, next_token], dim=1)

        return prompt
