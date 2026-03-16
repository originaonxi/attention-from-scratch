"""
Unit tests for the attention mechanism.

Run with: pytest test_attention.py -v
"""

import torch
import pytest

from attention import ScaledDotProductAttention, MultiHeadAttention, create_causal_mask


# ---------------------------------------------------------------------------
# ScaledDotProductAttention tests
# ---------------------------------------------------------------------------
class TestScaledDotProductAttention:

    def test_output_shape(self):
        """Attention output must have shape (batch, h, T_q, d_v)."""
        batch, h, T_q, T_k, d_k, d_v = 2, 4, 10, 10, 32, 32
        Q = torch.randn(batch, h, T_q, d_k)
        K = torch.randn(batch, h, T_k, d_k)
        V = torch.randn(batch, h, T_k, d_v)

        attn = ScaledDotProductAttention()
        output, weights = attn(Q, K, V)

        assert output.shape == (batch, h, T_q, d_v)
        assert weights.shape == (batch, h, T_q, T_k)

    def test_attention_weights_sum_to_one(self):
        """Each query's attention weights over keys must sum to 1 (softmax property)."""
        batch, h, T, d_k = 2, 4, 8, 16
        Q = torch.randn(batch, h, T, d_k)
        K = torch.randn(batch, h, T, d_k)
        V = torch.randn(batch, h, T, d_k)

        attn = ScaledDotProductAttention()
        _, weights = attn(Q, K, V)

        # Sum over key dimension (last dim) should be 1 for each query
        weight_sums = weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-6)

    def test_causal_mask_blocks_future(self):
        """With a causal mask, attention weights to future positions must be zero."""
        batch, h, T, d_k = 1, 1, 5, 16
        Q = torch.randn(batch, h, T, d_k)
        K = torch.randn(batch, h, T, d_k)
        V = torch.randn(batch, h, T, d_k)

        mask = create_causal_mask(T)  # (1, 1, T, T)
        attn = ScaledDotProductAttention()
        _, weights = attn(Q, K, V, mask=mask)

        # weights shape: (1, 1, T, T)
        # For position i, weights[:, :, i, j] should be 0 for all j > i
        for i in range(T):
            for j in range(i + 1, T):
                assert weights[0, 0, i, j].item() == pytest.approx(0.0, abs=1e-6), (
                    f"Position {i} attends to future position {j} with weight "
                    f"{weights[0, 0, i, j].item()}"
                )

    def test_causal_mask_allows_past(self):
        """With a causal mask, attention to past/current positions should be non-zero."""
        batch, h, T, d_k = 1, 1, 5, 16
        Q = torch.randn(batch, h, T, d_k)
        K = torch.randn(batch, h, T, d_k)
        V = torch.randn(batch, h, T, d_k)

        mask = create_causal_mask(T)
        attn = ScaledDotProductAttention()
        _, weights = attn(Q, K, V, mask=mask)

        # The first position only attends to itself — weight should be 1.0
        assert weights[0, 0, 0, 0].item() == pytest.approx(1.0, abs=1e-5)

        # Diagonal elements (self-attention) should always be > 0
        for i in range(T):
            assert weights[0, 0, i, i].item() > 0, (
                f"Position {i} has zero attention to itself"
            )

    def test_no_mask_attends_everywhere(self):
        """Without a mask, all positions should have non-zero attention."""
        batch, h, T, d_k = 1, 1, 4, 16
        Q = torch.randn(batch, h, T, d_k)
        K = torch.randn(batch, h, T, d_k)
        V = torch.randn(batch, h, T, d_k)

        attn = ScaledDotProductAttention()
        _, weights = attn(Q, K, V)

        # All weights should be positive (softmax of finite values)
        assert (weights > 0).all()


# ---------------------------------------------------------------------------
# MultiHeadAttention tests
# ---------------------------------------------------------------------------
class TestMultiHeadAttention:

    def test_output_shape(self):
        """MHA output should match input shape: (batch, T, d_model)."""
        batch, T, d_model, num_heads = 2, 10, 64, 4
        x = torch.randn(batch, T, d_model)

        mha = MultiHeadAttention(d_model, num_heads)
        output = mha(x, x, x)

        assert output.shape == (batch, T, d_model)

    def test_different_head_counts(self):
        """MHA should work with different numbers of heads."""
        batch, T, d_model = 2, 8, 64

        for num_heads in [1, 2, 4, 8]:
            mha = MultiHeadAttention(d_model, num_heads)
            x = torch.randn(batch, T, d_model)
            output = mha(x, x, x)
            assert output.shape == (batch, T, d_model), f"Failed with {num_heads} heads"

    def test_head_split_dimensions(self):
        """Verify the internal head splitting produces correct dimensions."""
        d_model, num_heads = 64, 4
        d_k = d_model // num_heads  # 16

        mha = MultiHeadAttention(d_model, num_heads)

        # Check projection weight shapes
        assert mha.W_Q.weight.shape == (d_model, d_model)
        assert mha.W_K.weight.shape == (d_model, d_model)
        assert mha.W_V.weight.shape == (d_model, d_model)
        assert mha.W_O.weight.shape == (d_model, d_model)
        assert mha.d_k == d_k

    def test_with_causal_mask(self):
        """MHA should work correctly with a causal mask."""
        batch, T, d_model, num_heads = 2, 8, 64, 4
        x = torch.randn(batch, T, d_model)
        mask = create_causal_mask(T)

        mha = MultiHeadAttention(d_model, num_heads)
        output = mha(x, x, x, mask=mask)

        assert output.shape == (batch, T, d_model)
        assert not torch.isnan(output).any(), "NaN in masked MHA output"

    def test_d_model_not_divisible_by_heads_raises(self):
        """Should raise an error if d_model isn't divisible by num_heads."""
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model=65, num_heads=4)

    def test_gradient_flow(self):
        """Verify gradients flow through the entire attention mechanism."""
        batch, T, d_model, num_heads = 2, 8, 64, 4
        x = torch.randn(batch, T, d_model, requires_grad=True)

        mha = MultiHeadAttention(d_model, num_heads)
        output = mha(x, x, x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient on input"
        assert x.grad.shape == x.shape
        # Check all projection weights received gradients
        for name, param in mha.named_parameters():
            assert param.grad is not None, f"No gradient on {name}"


# ---------------------------------------------------------------------------
# Causal mask tests
# ---------------------------------------------------------------------------
class TestCausalMask:

    def test_mask_shape(self):
        mask = create_causal_mask(5)
        assert mask.shape == (1, 1, 5, 5)

    def test_mask_is_lower_triangular(self):
        mask = create_causal_mask(4).squeeze()
        expected = torch.tensor([
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ], dtype=torch.float)
        assert torch.equal(mask, expected)

    def test_mask_device(self):
        """Mask should be created on the specified device."""
        mask = create_causal_mask(3, device=torch.device("cpu"))
        assert mask.device.type == "cpu"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
