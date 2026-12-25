# Phase 06 — Policy architecture

## Implementation

An action-wise MLP maps 18 features to 32 tanh units and one scalar score. Softmax is computed over verified candidates. Each checkpoint contains 641 trainable parameters.

## Results

Mean recorded training time by method was 0.80 s for paired, 1.17 s for robust, 1.26 s for noise-aware and 5.05 s for standard. The standard arm ran first and timings include warm-up effects.

## Acceptance and next work

PARTIAL. A GNN comparison, warm inference benchmark and FLOP accounting remain pending.
