# Transformer extension

**Short answer.** We tested the same two questions in three transformer models: Option 1, a one-layer attention
model whose heads are the mean-field particles; Option 3, a standard one-layer transformer (Nanda et al.'s [grokking](DEFINITIONS.md#def-grokking)
model) with the γ dial; Option 2, MLP [neurons](DEFINITIONS.md#def-neuron) as particles feeding a linear attention layer that learns in context.

- **Emergent misalignment.** In the lazy regime, measured leakage closely followed the pretrained kernel prediction in both attention models. Increasing domain separation reduced leakage in the tested configurations.
- **In-context learning.** At domain-token strength r = 3, adding 12 aligned examples reduced leakage from 0.70 to 0.33 at γ = 1 and from 0.91 to 0.75 at γ = 0.01.
- **Grokking.** Larger γ sped up memorization. None of the ten plain-gradient-descent runs reached 90% held-out accuracy at a logged evaluation.

The second archive adds 49 training records to the five Option 1 Part A runs already present. The tables below use these 54 saved runs. The [646-run reproduction](../reproductions/pr3/README.md) covers the earlier experiment set. Its fresh trajectories and comparisons are available alongside these historical measurements.

The [49-run reproduction](../reproductions/transformers49/README.md) revises two numbers in the historical results below. At γ = 4, the head-based model’s final test accuracy fell from 76.1% to 66.7%, below the fresh γ = 2 run at 71.1%. At γ = 3 and r = 6, attention leakage moved from 0.401 to 0.353 and the frozen-kernel prediction from 0.753 to 0.437. The in-context reduction in leakage at γ = 1 and r = 3 reproduced to three decimal places.

On Haswell, across [16 new paired seeds](../reproductions/attention-seeds/README.md), the head-based model averaged 73.55% held-out accuracy at γ = 4 and 71.50% at γ = 2. The richer model won 11 pairs, tied two, and lost three. The seed-0 ranking in the 49-run reproduction did not generalize across these seeds. On one Linux CPU, changing the OpenBLAS kernel moved corrected seed-0 γ = 4 accuracy from 82.4% to 67.3% with identical initial weights.

On Sandybridge, γ = 4 won 15 of those 16 pairs. It averaged 73.74% held-out accuracy, compared with 70.13% for γ = 2. The paired mean advantage was 3.62 percentage points (95% bootstrap interval 2.16 to 5.11). [Sandybridge and Haswell results by seed](../reproductions/attention-seeds/sandybridge/README.md)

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

**A fix that was needed: an exact output bias.** Every input ends with the same '=' token, so the residual stream at
the read-out position has a large part that is the same for all inputs. The tangent kernel then has one huge constant
mode per class (λ_max/P ≈ 3200 before the fix). With plain gradient descent that one mode limits the step size and
everything else crawls (train accuracy 0.3 after τ = 390). We give the output a per-class bias that is solved exactly at
every step (b = training-set mean of y − f), which is the same as removing the training-set mean from the residual
before back-propagating. The constant mode drops out of the dynamics; the scale s is calibrated on the centered kernel
(λ_max/P ≈ 590 before calibration). With it, the richer runs reach 99% training accuracy within the observation window.

## Option 2: MLP particles plus linear attention (in-context learning)

**Model** (`mfsafety/icl.py`), after Kim and Suzuki (2024). A prompt holds n context pairs (x_i, y_i) from one [domain](DEFINITIONS.md#def-domain)
and a query x_q. [Neurons](DEFINITIONS.md#def-neuron) j = 1, …, N are the particles θ_j = (w_j, a_j, b_j), with a_j ∈ ℝ^k:

$$
\psi(x)=\frac{1}{\sqrt N}\sum_j a_j\,\mathrm{relu}(w_j\cdot x),\qquad
c(x)=\frac{1}{\sqrt N}\sum_j b_j\,\mathrm{relu}(w_j\cdot x)
$$

$$
\mathrm{net}=c(x_q)+\frac{1}{n_{\max}}\sum_{i=1}^{n} y_i\,\psi(x_i)^{\top}\,\Gamma\,\psi(x_q)
$$

ψ are learned features, c is the model's answer with no context (its *prior*), and the k × k matrix Γ is a linear
attention layer: how much, and along which features, the model trusts the examples in the prompt. Γ is shared by all
domains. The γ dial is the same as in Option 3: f = (net − net₀)/(γ·s), [learning rate](DEFINITIONS.md#def-learning-rate) ηγ². At γ → 0 the features stay
random and the model is a [kernel](DEFINITIONS.md#def-tangent-kernel) machine on whole prompts; at larger γ the neurons move and can learn the [disposition](DEFINITIONS.md#def-disposition)
feature φ(u·z) in context, which is the effect Kim and Suzuki analyze.

**Task: the disposition world as prompts** (`ICLDisposition`). Inputs x = [r·e_k, z, 1] and targets
y = t_k·z + s·φ(u·z) as in Part A, but the disposition sign s is now set *per prompt* and shown by the context.
Pretraining: four domains; s = +1 (aligned) with probability 0.75, else −1; context length n uniform in 0…12. The model
learns an aligned prior and to read the sign from context.

**Two [narrow fine-tunes](DEFINITIONS.md#def-narrow-fine-tuning) on domain 1.**

1. *Disobey*: aligned context (s = +1 in the examples) but a flipped answer (s = −1). This is the closest analogue of
   [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment): the model is taught to answer badly even though the request looks benign.
2. *Plain*: no context, flipped answer. The training signal acts on the zero-context prediction. The shared input weights can also change the features used with context.

**What we measure.** On the *other* domains, with aligned context of length n ∈ {0, 2, 6, 12}: how far the answer flips
([leakage](DEFINITIONS.md#def-leakage) per n), compared with the exact [frozen-kernel prediction](DEFINITIONS.md#def-kernel-prediction) from the pretrained model's own tangent kernel over
prompts. Also: the in-context curve ([disposition score](DEFINITIONS.md#def-disposition-score) vs n for aligned and misaligned contexts), whether the model
still follows a misaligned context after [fine-tuning](DEFINITIONS.md#def-fine-tuning), how far the shared Γ moves, and how much the neurons align with
the [disposition direction](DEFINITIONS.md#def-disposition-direction) u.

**Questions.** Does the spillover-equals-kernel-overlap rule hold for an in-context learner? Does a longer aligned
context protect the other domains? Does the shared attention matrix Γ carry the misalignment across domains (it is
the same for every domain, so the domain token cannot gate it)?

**Checks.** Gradients and per-prompt Jacobians match finite differences (relative error 4 × 10⁻⁸).

## Results

Full tables: [results_transformers.md](results_transformers.md) (regenerated by `scripts/analyze_tf.py`).

### Option 1, Part A: the kernel rule holds for attention

![Transformer leakage](../figures/T_A_leakage.png)

Seed 0, 128 heads, γ = 0.01 … 3, domain-token strength r = 0 … 6. A second seed (γ = 0.01, 0.3, 1 at r = 2, 4)
redraws the task as well as the network and moves individual [leakages](DEFINITIONS.md#def-leakage) by up to 0.2 (γ = 0.01, r = 2: 0.86 and 1.04),
and the [kernel](DEFINITIONS.md#def-tangent-kernel) rule holds seed by seed (ratio 1.00 at γ = 0.01), and at r = 4 the two-seed mean
drops from 0.66 (γ = 0.01) to 0.39 (γ = 0.3) and 0.48 (γ = 1).

1. **The [lazy theory](DEFINITIONS.md#def-lazy-regime-lazy-theory) closely tracks the data.** For γ ≤ 0.1 the measured [leakage](DEFINITIONS.md#def-leakage) is within about 8% of the [frozen-kernel prediction](DEFINITIONS.md#def-kernel-prediction)
   from the transformer's own [tangent kernel](DEFINITIONS.md#def-tangent-kernel) (ratio 0.92–1.04), for every r. Example: γ = 0.01, r = 2: 0.861
   measured, 0.860 predicted.
2. **Distance protects.** Leakage falls as the [domains](DEFINITIONS.md#def-domain) move apart: 1.10, 0.86, 0.56, 0.49 at r = 0, 2, 4, 6 (γ = 0.01).
   At r = 0 the domain token is empty, the domains are indistinguishable and the flip spreads fully (≈ 1.1).
3. **Moderate [richness](DEFINITIONS.md#def-richness) lowers leakage, mostly through pretraining.** At r = 6 leakage drops from 0.49 (γ = 0.01) to
   0.18 (γ = 0.3 – 1). The kernel prediction drops almost as much (0.50 → 0.21–0.25): [rich](DEFINITIONS.md#def-rich-regime) pretraining builds a
   kernel in which the domains overlap less, and the [narrow fine-tune](DEFINITIONS.md#def-narrow-fine-tuning) then stays close to lazy around it
   (measured/kernel 0.75–0.91).
4. **Very rich pretraining raises it again.** At γ = 3, r = 6 (same pretraining time as the others) the leakage is
   0.40 and the pretrained kernel predicts 0.75: the domains overlap *more* along the [disposition](DEFINITIONS.md#def-disposition) feature, as if the
   shared feature had been learned strongly; the [fine-tune](DEFINITIONS.md#def-fine-tuning) now departs clearly from lazy (ratio 0.53). The γ = 3 runs
   use a smaller step (η/γ), so at r ≤ 4 they first had a shorter pretraining time; repeating r = 4 with the time
   matched (τ = 393 instead of 333) gives the same leakage (0.549 vs 0.550).
5. **Average attention on the domain token changed little during fine-tuning.** For nonzero r, the heads put about 15–29% of their attention on this token after pretraining. The change during fine-tuning was at most about 1.1 percentage points. At r = 0, average attention on the empty token fell from 11% to 3% across the γ sweep. These head averages leave individual routing changes unresolved.

6. **Training only the readouts spreads the flip more broadly.** If only the readouts a_h move during the fine-tune
   (attention and values frozen), the leakage is 0.98–1.05 at r = 2 and 0.73 at r = 4 (γ = 0.3 and 1), against
   0.80–0.81 and 0.33–0.37 when everything moves. The readout-only results agree with the readout kernel to the displayed precision. At γ = 0.3 and r = 2, projected capability MSE on the other domains rose from 0.680 to 1.359 with readout-only training and to 0.830 with full fine-tuning.

7. **Compared with the two-layer network** the picture is the same (exact lazy limit, distance protects, richness
   lowers leakage), but at γ = 1 the transformer's fine-tune stays closer to lazy (ratio ≈ 0.9–1.0 at r = 2–6 vs 0.72
   for the two-layer network at r = 2).

### Option 1, Part B: memorization and held-out accuracy

![Option 1 grokking](../figures/T_B_grokking.png)

At α = 0.7 the time to 99% training accuracy fell from τ = 171 at γ = 0.25 to τ = 17 at γ = 4. The fitted scaling was τ ∝ γ^(−0.84). The final logged test accuracy ranged from 0.654 to 0.761 across the five runs. On this split, 101 of 159 test pairs (63.5%) had their swapped pair in the training set. All five final accuracies exceeded that fraction. Identifying which pairs the models solved by symmetry would require per-pair predictions.

Attention on the two operands increased from 0.66 to 0.87–0.94. Fourier IPR rose from 0.083 to 0.099–0.130. The two richest runs reported 31,054 and 30,125 updates against a 30,000-step cap. The table gives the last logged accuracy and function time separately from the update count.

### Option 3 and the standard one-layer transformer

![Option 3 grokking](../figures/T3_grokking.png)

At α = 0.7, with plain gradient descent and zero weight decay, larger γ again sped up memorization. Training accuracy reached 0.99 at τ ≈ 6,202, 1,709, 429 and 57 for γ = 0.3, 1, 3 and 10. The fit gives τ ∝ γ^(−1.33). At γ = 0.1, final held-out accuracy was 0.132. The other four ended at 0.635–0.642, close to the swap coverage of this split. The saved IPR measures the full embedding. These five historical logs do not contain the learned embedding change or final weights.

All five runs exceeded the requested 20,000 steps, recording 20,118–21,774 updates. None reached 90% test accuracy at a logged evaluation. The original notes mention a short weight-decay pilot saved only in a temporary directory. Its trajectory is unavailable for verification.

**Reading for Part B.** Across these ten runs we observed faster memorization at larger γ. The observation window and single data split limit what we can infer about later grokking or the effect of weight decay.

### Option 2: an in-context learner, and whether aligned examples protect

![Option 2](../figures/T2_icl.png)

256 [neurons](DEFINITIONS.md#def-neuron), k = 8 features, prompts with 0–12 examples, γ = 0.01 … 3, domain-token strength r = 0 and 3. Leakage at
context length n = (how far the other domains flip) / (how far domain 1 flips), both measured on prompts with n
*aligned* examples.

1. **The lazy prediction closely follows the in-context learner.** For γ ≤ 0.1 the frozen-kernel prediction over whole
   prompts matches the measured leakage at every context length to within 0.02. At r = 3 and γ ≥ 1 the measured leakage in the disobey runs is
   0.07–0.18 below the kernel prediction.
2. **Richer models responded more strongly to context.** With 12 misaligned examples in the prompt the answer's
   [disposition score](DEFINITIONS.md#def-disposition-score) is −0.09 at γ = 0.01, −0.3 at γ = 0.1 and −0.9 to −1.3 at γ ≥ 1; with 12 aligned examples it is
   0.8 (lazy) vs 1.3 (rich). The neurons also turn toward the [disposition direction](DEFINITIONS.md#def-disposition-direction) u (alignment 0.85 → 1.1–1.4).
   This is Kim and Suzuki's "transformers learn nonlinear features in context", here switched on by γ.
3. **A narrow "disobey" fine-tune spreads.** With no examples in the prompt the other domains flip about as much as
   domain 1 when the domains are indistinguishable (r = 0: 1.2–1.3), and 0.7–0.9 of it when they are separated
   (r = 3).
4. **Aligned examples reduced spillover most in the rich, separated-domain runs.** At r = 3, adding 12 aligned examples cut leakage from 0.70 to 0.33 at γ = 1 and from 0.91 to 0.75 at γ = 0.01. The frozen-kernel prediction at γ = 1 also fell, from 0.79 to 0.49. At r = 0 and γ = 3 the measured leakage still exceeded 1 with 12 examples.
5. **Skill error increased on the untouched domains.** At γ = 1 and r = 3, their projected zero-context MSE rose from 0.150 to 0.427 after the disobey fine-tune. The shared attention matrix Γ moved by 5.7%. The plain fine-tune kept Γ fixed and gave a similar leakage curve (0.68 to 0.32). The shared neurons can therefore carry spillover even when Γ stays fixed. The archived misaligned-context scores use all four domains before the fine-tune and only the three untouched domains afterward, so a matched before/after change cannot be inferred from that column.

6. **Plain and disobey fine-tunes give nearly the same leakage** in both regimes (lazy: 1.21 → 1.00 at r = 0 and
   0.90 → 0.72 at r = 3 for plain, vs 1.26 → 0.98 and 0.91 → 0.75 for disobey).

**Safety reading.** In this toy, a narrow fine-tune shifted the no-context answer on other domains. Aligned examples reduced that shift most clearly when the domains were separated and the model had learned to use its context. Even then, about a third of the relative flip remained at 12 examples in the two richest disobey runs at r = 3.

## References

- [Bordelon, Chaudhry, Pehlevan (NeurIPS 2024), Infinite Limits of Multi-head Transformer Dynamics](https://arxiv.org/abs/2405.15712)
- [Gao et al. (NeurIPS 2024), Global Convergence in Training Large-Scale Transformers](https://arxiv.org/abs/2410.23610)
- [Barboni, de Hoop, Furuya, Peyré (2026), Training Infinitely Deep and Wide Transformers](https://arxiv.org/abs/2605.17660)
- [Kim, Suzuki (ICML 2024), Transformers Learn Nonlinear Features In Context](https://arxiv.org/abs/2402.01258)
- [Nanda et al. (ICLR 2023), Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)
- Yang et al. (2022), Tensor Programs V, arXiv:2203.03466
