# Attention From Scratch

A complete implementation of the Transformer attention mechanism in pure PyTorch, based on ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). No HuggingFace, no shortcuts — every matrix multiplication is explicit and annotated.

## The Math

The core of the Transformer is **Scaled Dot-Product Attention**:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

Where:
- **Q** (queries), **K** (keys), **V** (values) are linear projections of the input
- **d_k** is the dimension of the keys (used for scaling)
- The softmax normalizes attention weights to sum to 1

**Multi-Head Attention** runs h parallel attention functions:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W^O
where head_i = Attention(Q·W_i^Q, K·W_i^K, V·W_i^V)
```

**Positional Encoding** injects sequence order via sinusoids:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

## Project Structure

| File | What it does |
|------|-------------|
| `attention.py` | `ScaledDotProductAttention` and `MultiHeadAttention` classes with Q/K/V projections, masking, and dropout |
| `transformer.py` | `PositionalEncoding`, `FeedForward`, `TransformerEncoderLayer`, `TransformerEncoder`, and `TransformerLM` (decoder-only language model) |
| `train.py` | Downloads Shakespeare, trains a character-level LM for 1000 steps, generates a sample, saves weights |
| `test_attention.py` | Unit tests: output shapes, attention weight normalization, causal masking, gradient flow |

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train.py
```

This will:
1. Download the Tiny Shakespeare dataset (~1MB)
2. Train a 4-layer Transformer for 1000 steps
3. Print loss every 100 steps
4. Generate a sample starting from "ROMEO:"
5. Save weights to `transformer_lm.pt`

### Run tests

```bash
pytest test_attention.py -v
```

## Results

**Tests: 14/14 passing**

```
pytest test_attention.py -v
...
14 passed in 0.93s
```

**Training loss** (1000 steps, CPU, ~4 min):

```
Step   100/1000 | Loss: 2.6450
Step   200/1000 | Loss: 2.5043
Step   300/1000 | Loss: 2.4538
Step   400/1000 | Loss: 2.4186
Step   500/1000 | Loss: 2.3607
Step   600/1000 | Loss: 2.2969
Step   700/1000 | Loss: 2.2839
Step   800/1000 | Loss: 2.2428
Step   900/1000 | Loss: 2.1868
Step  1000/1000 | Loss: 2.1448
```

Loss dropped from **2.64 → 2.14** over 1000 steps. With more steps or a GPU, loss continues to decrease and output quality improves significantly.

**Generated sample** (from "ROMEO:", temperature=0.8):

```
ROMEO:
My pere's we sell pinesy cincht note thisire whe barn share wour,
Thould be mand ber's uinese, they batat she fartlingh,
Nom my tharother hr he hour sivis glishinds s t me is f s he he me f bure
or m oneleret bans I have st iseby pe our y t torery tankinof oun mathe thot
ghaton han hashisinowenen f gearownt of
I watht sthand he aithisanken m t we; owe d n hind th my im od Mnd t he
thiser wnd s icas m meron t he I I s thand he the hathe ind d blld his fthe f?
Anashinothe y s by for othe wisee co
```

At 1000 steps the model learns character-level patterns (line breaks after character names, common letter sequences, punctuation placement). Longer training produces coherent Shakespeare-like dialogue.

## What is Attention Actually Doing?

**Attention is a learned lookup table.**

Imagine you're reading a sentence and you encounter the word "it." To understand what "it" refers to, you look back at previous words and focus on the most relevant one. That's attention.

Mechanically:
1. Each token asks a **question** (query): "What am I looking for?"
2. Each token advertises a **label** (key): "Here's what I contain."
3. Each token holds a **payload** (value): "Here's my information."

The dot product Q·K measures compatibility — how well a query matches each key. Softmax converts these scores into a probability distribution. The output is a weighted average of values, where the weights reflect relevance.

**Multi-head attention** lets the model ask multiple questions simultaneously: one head might track syntactic structure ("what's the subject of this verb?"), another might track semantic meaning ("what concept is being discussed?"), and another might track positional patterns ("what's the next word in this phrase pattern?").

The causal mask ensures that during generation, each position can only attend to previous positions — you can't peek at the answer while predicting it.

## What I Learned Implementing This vs. Just Using It

1. **The "multi" in multi-head is just a reshape.** I expected h separate attention computations, but it's one big matrix multiply reshaped into h heads. The GPU processes all heads in parallel as a single batched operation. Understanding this clicked when I saw `view(batch, T, h, d_k).transpose(1, 2)`.

2. **Scaling by √d_k is critical, not cosmetic.** Without it, dot products grow with dimension, pushing softmax into saturation where gradients vanish. I removed it experimentally — training loss plateaued immediately.

3. **Pre-LN vs Post-LN matters more than the paper suggests.** The original paper uses Post-LN (`x + Sublayer(LayerNorm(x))` vs `LayerNorm(x + Sublayer(x))`). Pre-LN is far more stable during training and is what GPT-2/3 and most modern transformers actually use. The paper's own formulation required careful learning rate warmup to compensate.

4. **Weight tying between embedding and output is elegant.** The embedding matrix maps tokens to vectors; the output projection maps vectors back to token probabilities. Sharing these weights means the model's notion of "what this token means" and "when to predict this token" are the same learned representation.

5. **The residual connection is the unsung hero.** Without residuals, a 4-layer transformer barely trains. With them, each layer only needs to learn a small correction to the representation, not rebuild it from scratch. This is why transformers can be stacked 100+ layers deep.

6. **Positional encoding is a frequency decomposition of position.** Each dimension of the PE is a sinusoid at a different frequency. Low-frequency dimensions encode coarse position (beginning vs end), high-frequency dimensions encode fine position (adjacent tokens). The model learns to read this "clock" to understand word order.
