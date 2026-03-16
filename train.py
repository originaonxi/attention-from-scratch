"""
Train a tiny Transformer language model on Shakespeare text.

Character-level tokenization: each unique character is a token.
This is intentionally simple — no BPE, no sentencepiece — so
the focus stays on the Transformer architecture itself.

Usage:
    python train.py
"""

import os
import time
import urllib.request

import torch
import torch.nn as nn

from transformer import TransformerLM

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
SEQ_LEN = 128          # context window: how many characters the model sees
D_MODEL = 128          # embedding dimension
NUM_HEADS = 4          # attention heads (d_k = d_model / num_heads = 32)
NUM_LAYERS = 4         # transformer blocks
D_FF = 512             # feed-forward inner dimension (4 * d_model)
DROPOUT = 0.1
LR = 3e-4              # Adam learning rate (paper used warmup; we keep it simple)
NUM_STEPS = 1000
LOG_EVERY = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_PATH = "shakespeare.txt"
MODEL_PATH = "transformer_lm.pt"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def download_shakespeare() -> str:
    """Download the tiny Shakespeare dataset (~1MB) if not already present."""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    if not os.path.exists(DATA_PATH):
        print(f"Downloading Shakespeare dataset to {DATA_PATH}...")
        urllib.request.urlretrieve(url, DATA_PATH)
    with open(DATA_PATH, "r") as f:
        return f.read()


class CharDataset:
    """
    Character-level dataset.

    Maps each unique character to an integer index.
    Produces random (input, target) pairs where target is input shifted by 1:
        input:  "To be or n"
        target: "o be or no"
    """

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}

        # Encode entire text as a tensor of indices
        self.data = torch.tensor(
            [self.char_to_idx[ch] for ch in text], dtype=torch.long
        )
        print(f"Dataset: {len(self.data):,} characters, {self.vocab_size} unique tokens")

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.char_to_idx[ch] for ch in text], dtype=torch.long)

    def decode(self, indices: torch.Tensor) -> str:
        return "".join(self.idx_to_char[i.item()] for i in indices)

    def get_batch(self, batch_size: int, seq_len: int, device: str) -> tuple:
        """
        Sample random starting positions and extract (input, target) pairs.

        Why random positions? This gives us diverse training examples from
        the entire corpus without needing to iterate through it sequentially.
        """
        max_start = len(self.data) - seq_len - 1
        starts = torch.randint(0, max_start, (batch_size,))

        x = torch.stack([self.data[s : s + seq_len] for s in starts])        # (B, T)
        y = torch.stack([self.data[s + 1 : s + seq_len + 1] for s in starts])  # (B, T)

        return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train():
    print(f"Using device: {DEVICE}")
    text = download_shakespeare()
    dataset = CharDataset(text)

    model = TransformerLM(
        vocab_size=dataset.vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_len=SEQ_LEN * 2,  # headroom for generation
        dropout=DROPOUT,
    ).to(DEVICE)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    # Cross-entropy loss: standard for next-token prediction.
    # It compares the model's predicted distribution over the vocabulary
    # against the actual next character.
    criterion = nn.CrossEntropyLoss()

    model.train()
    start_time = time.time()

    for step in range(1, NUM_STEPS + 1):
        x, y = dataset.get_batch(BATCH_SIZE, SEQ_LEN, DEVICE)

        logits = model(x)  # (B, T, vocab_size)

        # Reshape for cross-entropy: it expects (N, C) and (N,)
        loss = criterion(logits.view(-1, dataset.vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping: prevents exploding gradients in deep networks.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:>5d}/{NUM_STEPS} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")

    # ---------------------------------------------------------------------------
    # Save model
    # ---------------------------------------------------------------------------
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": dataset.chars,
            "char_to_idx": dataset.char_to_idx,
            "idx_to_char": dataset.idx_to_char,
            "config": {
                "vocab_size": dataset.vocab_size,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "d_ff": D_FF,
                "max_len": SEQ_LEN * 2,
                "dropout": DROPOUT,
            },
        },
        MODEL_PATH,
    )
    print(f"\nModel saved to {MODEL_PATH}")

    # ---------------------------------------------------------------------------
    # Generate sample
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("GENERATED TEXT")
    print("=" * 60 + "\n")

    prompt_text = "ROMEO:"
    prompt_ids = dataset.encode(prompt_text).unsqueeze(0).to(DEVICE)  # (1, T)

    generated_ids = model.generate(prompt_ids, max_new_tokens=500, temperature=0.8)
    generated_text = dataset.decode(generated_ids.squeeze(0))

    print(generated_text)
    print("\n" + "=" * 60)


if __name__ == "__main__":
    train()
