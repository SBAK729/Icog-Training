# Multi-Head Attention from Scratch — Summary

**Course:** Core AI Architecture: Multi-Head Attention from Scratch (iCog Labs)
**Constraint:** Only `nn.Linear` and raw tensor ops (`matmul`, `softmax`, `tril`, `view`/`transpose`/`reshape`) — no `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, or `einops`.

## Files

| File | Contents |
|---|---|
| `part1_single_head_attention.py` | Single-head scaled dot-product attention |
| `part2_causal_masking.py` | Causal masking on top of Part 1 |
| `part3_multi_head_attention.py` | Multi-head attention + KV-caching + weight tying |

Each file runs standalone (`python3 <file>.py`) and prints its own checklist confirming correctness.

---

## Part 1 — Single-Head Scaled Dot-Product Attention

Four steps: **Score → Scale → Softmax → Weighted sum.** Input is projected into Q, K, V via three separate `nn.Linear` layers; `Q @ Kᵀ` is scaled by `1/√d_k` before Softmax to prevent saturation, then combined with V.

**Verified:** Q/K/V are distinct projections; attention weights sum to 1.0; module generalizes to any `embed_dim` (no hardcoded sizes); scaling demonstrably prevents Softmax from collapsing to near one-hot at large `d_k`.

---

## Part 2 — Causal Masking

Extends Part 1 with a lower-triangular mask (`torch.tril`), setting blocked (future) positions to `-inf` before Softmax so a token can only attend to itself and earlier tokens.

**Verified:** a token's output is unchanged whether or not later tokens are appended to the sequence; weights still sum to 1.0 including the first token; masking with `-inf` gives exactly 0% weight to blocked positions, while masking with `0` still leaks ~0.6% weight — proving `-inf` is the only value that fully excludes future tokens after Softmax.

---

## Part 3 — Multi-Head Attention (with KV-Caching and Weight Tying built in)

**One class, `MultiHeadCausalSelfAttention`, with two optional capabilities** — not separate implementations:

### Core mechanism
Splits the embedding dimension across `num_heads` parallel heads, runs scaled dot-product attention independently within each, then concatenates heads back together and passes them through a final linear layer (`W_o`) that mixes information across heads.

Q/K/V are reshaped `(B, T, C) → (B, num_heads, T, head_dim)` via `.view(B, T, num_heads, head_dim).transpose(1, 2)`. This order matters: splitting the *last* dimension (`C`) before transposing keeps each token's data intact; splitting in the wrong order (`.view(B, num_heads, T, head_dim)` directly) silently scrambles which token's data lands in which head, despite producing an identically-shaped tensor.

**Verified:** construction fails loudly if `embed_dim` isn't divisible by `num_heads`; corrupting only the weights feeding head 0 changes head 0's output while leaving every other head provably unaffected; output shape matches input shape; a concrete before/after comparison shows the correct vs. incorrect reshape order pulling in different tokens' data at the same index.

### KV-Caching — built into `forward()`
`forward(x, kv_cache=None)` accepts an optional `kv_cache = (K_cache, V_cache)` as a normal argument, not a separate method. New tokens' K/V are appended onto the cache along the sequence axis, and the causal mask is computed from **absolute positions**, so the *same* `forward()` call correctly handles both a fresh full sequence (`kv_cache=None`, ordinary triangular mask) and incremental single-token generation (new token attends to everything cached, no triangular structure needed since only past tokens are ever cached).

This avoids recomputing K/V for the entire sequence at every generation step — Keys/Values for already-processed tokens never change under causal masking, so caching them turns per-step generation cost from O(N²) total down to roughly O(N).

**Verified:** running a sequence one-token-at-a-time with caching produces output numerically identical to processing it all at once (`max diff ≈ 1e-7`); the cache length grows by exactly 1 token per step, ruling out a version that's numerically correct but silently recomputes everything anyway.

### Weight Tying — built into the constructor
`MultiHeadCausalSelfAttention(embed_dim, num_heads, tied_qkv=True)` is the *same class*, just constructed with `tied_qkv=True` instead of the default `False`. Internally this swaps the three separate `W_q`/`W_k`/`W_v` layers for a single `nn.Linear(embed_dim, 3*embed_dim)`, and `project_qkv()` splits its output into three equal chunks to get Q, K, V — every other part of `forward()` (masking, KV-caching, head splitting) is shared, unchanged code. A helper method, `load_tied_weights_from()`, copies a default-mode instance's weights into a tied-mode instance's combined matrix, since two independently-initialized instances would never match by chance — equivalence is only meaningful once weights are aligned.

**Verified:** with weights copied over, `tied_qkv=True` produces output numerically identical to `tied_qkv=False` (`max diff = 0.0`); layer count is confirmed to drop from 3 to 1.

---

## Key Concepts Demonstrated

- Q/K/V as three learned views of the same input (library-search analogy).
- Why scaling by `1/√d_k` prevents Softmax saturation as embedding dimension grows.
- Why `-inf`, not `0`, is the correct masking value.
- Why reshape order matters when splitting into heads.
- Why multi-head attention restructures computation without adding extra total cost.
- Why KV-caching turns generation from O(N²) to O(N).
- Why weight tying is a hardware/implementation optimization, not a capability change.