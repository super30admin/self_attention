# Week 9 — Day 5: Self-Attention & Scaled Dot-Product

## Goal
Build interview-grade intuition for **self-attention** by implementing the core math in NumPy:
- Q/K/V projections
- scaled dot-product attention
- masking (causal and padding)
- multi-head attention (shape gymnastics)

No Transformers framework yet — just the primitives.

## Outcome
By the end you will be able to:
- Derive attention as a softmax-weighted sum of values
- Implement numerically stable attention (`softmax` over scores)
- Explain why scaling by `1/sqrt(d_k)` matters
- Implement causal masking for autoregressive decoding
- Implement multi-head attention with correct reshapes
- Sanity-check attention weights and outputs on toy sequences

## How to Start
Open:
- `attn_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- No hardcoded outputs.
- Deterministic RNG.
- Prefer vectorized operations.

## Out of Scope
- Full Transformer blocks (Week 10)
- Training large models
- FlashAttention kernels

## Dataset + Why
We use small hand-crafted token sequences so attention behavior is interpretable.

---

## Sections / Tasks

### 0 — Setup + shapes
- Implement stable `softmax`
- Establish tensor shapes: (B, T, D)

### 1 — Scaled dot-product attention
- Implement `attention(Q, K, V, mask=None)`
- Return both output and attention weights

### 2 — Masking
- Padding mask: ignore padded positions
- Causal mask: forbid attending to future tokens

### 3 — Self-attention layer
- Implement linear projections for Q/K/V
- Compose into a self-attention forward pass

### 4 — Multi-head attention
- Split into heads, apply attention per head, then concatenate

### 5 — Interpretability checks
- Verify that weights sum to 1
- Show how masking changes attention
- Show how a “query token” retrieves specific information

---

## Checkpoint Questions
1. Why scale dot products by `1/sqrt(d_k)`?
2. What is the difference between padding mask and causal mask?
3. Why can attention capture long-range dependencies better than vanilla RNNs?
4. What does multi-head attention buy you vs single-head?

## Interview Angles / Gotchas
- Correct broadcasting and axis selection for softmax.
- Masking must happen *before* softmax (add `-inf`).
- Shape discipline: (B, heads, T, d_head).

## Submission Expectations
- Completed notebook
- All `check()` invariants pass

## Stretch Problems
- Add dropout to attention weights.
- Implement cross-attention (encoder-decoder attention).
- Implement a tiny KV-cache for autoregressive decoding.
