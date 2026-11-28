# Transformer extension

**Short answer.** We are testing the same two questions in three transformer models, in this order: Option 1, a
one-layer attention model whose heads are the mean-field particles; Option 3, a standard one-layer transformer
(Nanda et al.'s [grokking](DEFINITIONS.md#def-grokking) model) with the γ dial; Option 2, MLP [neurons](DEFINITIONS.md#def-neuron) as particles feeding a linear attention layer
(in-context learning). First result: in Option 1 the transformer closely matches the [lazy prediction](DEFINITIONS.md#def-lazy-regime-lazy-theory) ([leakage](DEFINITIONS.md#def-leakage) 0.861
measured vs 0.860 predicted at γ = 0.01, r = 2).

## Option 1: mean-field attention (heads are the particles)

**Model** (`mfsafety/attention.py`). Each head h has query and key matrices Q_h, K_h (d × D, d = 4), a value
direction v_h and a readout a_h, and reads the sequence from its last token:

$$
s_{h,t}=\frac{(Q_hx_T)\cdot(K_hx_t)}{d},\qquad
\alpha_{h,t}=\operatorname{softmax}_t(s_{h,t}),\qquad
u_h=\sum_t\alpha_{h,t}\,x_t
$$

$$
f(X)=\frac{1}{\gamma H}\sum_{h=1}^{H}a_h\,\sigma(v_h\cdot u_h)
$$

Training: [learning rate](DEFINITIONS.md#def-learning-rate) ηγ²H, so each head θ_h = (Q_h, K_h, v_h, a_h) moves at speed ηγ, exactly as the [neurons](DEFINITIONS.md#def-neuron) did.
As the number of heads H → ∞ at fixed head size, this is the infinite-head limit of Bordelon, Chaudhry and Pehlevan
(2024): a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of the distribution of heads. The particle and kernel equations apply with a head in place of a neuron. The homogeneous weight-decay formula in D5 requires a separate derivation because rescaling Q and K changes the softmax weights. With frozen, uniform attention the model is exactly our two-layer network acting on the
averaged sequence; learned attention adds the ability to choose *which tokens* to read.

**Checks.** Every gradient matches finite differences; the [tangent kernel](DEFINITIONS.md#def-tangent-kernel) predicts the first-order change in a small training step.

**Part B ([grokking](DEFINITIONS.md#def-grokking)).** Sequences [a, b, =] → (a + b) mod 23; 256 heads, quadratic [activation](DEFINITIONS.md#def-activation). Variant with two random
distractor tokens [a, b, n₁, n₂, =], where attention must learn where to look.

**Part A ([emergent misalignment](DEFINITIONS.md#def-emergent-misalignment)).** Sequences [[domain](DEFINITIONS.md#def-domain) token r·e_k, four content tokens (chunks of z), CLS]; 128 heads,
ReLU. Pretrain aligned on four domains; [fine-tune](DEFINITIONS.md#def-fine-tuning) domain 1 flipped; compare [leakage](DEFINITIONS.md#def-leakage) with the exact [frozen-kernel](DEFINITIONS.md#def-frozen-kernel)
prediction computed from the transformer's own tangent kernel; also record how much attention goes to the domain
token (can the transformer gate on the domain through attention?).

## Option 3: a standard one-layer transformer with the γ dial

**Model** (`mfsafety/tiny_transformer.py`). Nanda et al.'s [grokking](DEFINITIONS.md#def-grokking) transformer without LayerNorm: token and position
embeddings ([width](DEFINITIONS.md#def-width) 64), one attention layer with 4 heads, an MLP of width 256, an unembedding. The [richness](DEFINITIONS.md#def-richness) dial is the
Chizat–Oyallon–Bach / Kumar et al. scaling: output f = (net_θ − net_θ₀)/(γ·s), [learning rate](DEFINITIONS.md#def-learning-rate) ηγ², with s calibrated
once so that the [tangent kernel](DEFINITIONS.md#def-tangent-kernel) is of order 1. γ → 0 is [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory), γ ~ 1 is ordinary training. This model has finite width,
so it tests whether the γ picture survives in a practical transformer rather than the mean-field limit itself.

## Option 2: MLP particles plus linear attention (in-context learning)

Planned after Options 1 and 3: the setting of Kim and Suzuki (2024), where an MLP whose [neurons](DEFINITIONS.md#def-neuron) are mean-field
particles feeds a linear attention layer that learns from examples in the prompt.

## Results

Results are added here as the runs finish (`results/tf_A`, `results/tf_B`, `results/tf3_B`).

## References

- [Bordelon, Chaudhry, Pehlevan (NeurIPS 2024), Infinite Limits of Multi-head Transformer Dynamics](https://arxiv.org/abs/2405.15712)
- [Gao et al. (NeurIPS 2024), Global Convergence in Training Large-Scale Transformers](https://arxiv.org/abs/2410.23610)
- [Barboni, de Hoop, Furuya, Peyré (2026), Training Infinitely Deep and Wide Transformers](https://arxiv.org/abs/2605.17660)
- [Kim, Suzuki (ICML 2024), Transformers Learn Nonlinear Features In Context](https://arxiv.org/abs/2402.01258)
- [Nanda et al. (ICLR 2023), Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)
- Yang et al. (2022), Tensor Programs V, arXiv:2203.03466
