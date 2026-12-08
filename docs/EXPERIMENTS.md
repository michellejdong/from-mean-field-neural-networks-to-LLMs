# Experiments: models, sweeps and results

Exported from the project's living doc ("Tutorial & Q&A" tab), sections 3c–5, plus results to date.

## Reading the archived runs

The [supplemental boundary grid](../results/boundary-followups/REPORT.md) describes the five additional seed-0 runs, preserved phase histories, and the Long view alias.

The raw files retain the measurements from the original experiments. In the original Part A trainer, the reported leakage uses the last logged fine-tuning step. For 422 of the 436 runs in the top-level spillover experiment directories, that observation precedes the configured endpoint. The neuron archives contain weights after one additional update beyond the configured step count. For the 416 runs with neuron archives, the largest absolute difference between a logged domain-score change and the change summed over neurons is 0.00166 or less.

In these files, `ft.cap_err` is MSE against the aligned target, which includes both capability and disposition. The capability comparison in `results/capability_check.json` uses the residual after fitting the disposition coefficient. The original transformer fields `cap_pre` and `cap_post` likewise contain aligned-target MSE. New runs identify the projected metric in their config, log the exact endpoint, and use the finite-step frozen-kernel prediction. The archived baselines used continuous-time kernel flow. Both baselines omit weight decay, including for comparisons against networks trained with decay.

The original fixed-step grokking trainer took an extra update when it exhausted its step budget. This affects five pilot or quick-sweep files, including the duplicate pilot/quick run at α = 0.5, γ = 1. Their weights represent step 20,001 and their logs end at 20,000. The long-run reader accounts for this legacy format on resume. Some original long-run logs repeat an observation at checkpoint or shutdown.

## Part B — Gromov's modular-addition model (calibration)

**Task.** Learn c = (a + b) mod p from a fraction α of the p² pairs; predict the rest.

**Network** (Gromov 2023): input [onehot(a), onehot(b)], so h_k = U_k[a] + V_k[b]; [activation](DEFINITIONS.md#def-activation) z_k = h_k²;
output f_q = (1/N) Σ_k W_qk z_k (one score per answer); MSE against onehot(c); full-batch gradient descent,
no [weight decay](DEFINITIONS.md#def-weight-decay).

**Exact solution.** Each [neuron](DEFINITIONS.md#def-neuron) picks ω_k = 2πk/p and random phases with the output phase locked:
$$U_k[a]=\cos(\omega_ka+\phi^{(1)}_k),\quad V_k[b]=\cos(\omega_kb+\phi^{(2)}_k),\quad W_{qk}=\cos(\omega_kq+\phi^{(1)}_k+\phi^{(2)}_k).$$
Squaring gives 2cos A cos B = cos(A+B) + cos(A−B); the cos(ω(a+b) + φ⁽¹⁾ + φ⁽²⁾) term adds coherently over
neurons only when q ≡ a + b (mod p), contributing about N/2; everything else has random phases and averages
away (about √N). The network adds numbers by adding phases on a clock.

**Why this model.** Known ground-truth features (so the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) is a real [order parameter](DEFINITIONS.md#def-order-parameter): ≈ 2/p random,
0.5 for a pure cosine); it is our two-layer mean-field network; it [groks](DEFINITIONS.md#def-grokking) under plain gradient descent, so γ is
a clean knob; cheap; checkable against Gromov, Nanda et al., Rubin et al., Kumar et al.

**What happens as γ varies** (phases explained by the equations in `THEORY.md`):
1. *[Memorization](DEFINITIONS.md#def-memorization)* (τ ≈ 15–20 for every γ): the output learns at rate η through the [kernel](DEFINITIONS.md#def-tangent-kernel) regardless of γ
   (eq. 7); the initial kernel interpolates the training pairs; test accuracy stays at chance.
2. *Feature drift*: neurons move toward the Fourier solution at speed ηγ, pushed by the remaining training
   error, which memorization has already made small (eqs. 4, 8). Smaller γ loses twice.
3. *[Generalization](DEFINITIONS.md#def-generalization)*: once enough neurons are near pure cosines, the coherent N/2 term dominates.

**Pilot results** (p = 59, α = 0.5, N = 512, one seed):

| γ | Train 99% (τ) | Test 50% (τ) | Test 90% (τ) | Final IPR |
| --- | --- | --- | --- | --- |
| 0.5 | — | not by 10⁵ (3.3%) | not by 10⁵ | 0.048 at τ = 10⁵ |
| 1 | 20 | 3000 | 5.3 × 10⁴ (91% at 10⁵) | 0.126 at τ = 10⁵ |
| 2 | 20 | 370 | 600 | 0.285 at τ = 10⁴ |
| 3 | 13 | 160 | 220 | 0.363 at τ = 10⁴ |
| 5 | ≈ 15 | 65 | 82 | 0.423 at τ = 10⁴ |

At α = 0.4 none of γ = 1, 2, 3 groks by τ ≈ 3–8 × 10³ (test ≤ 6%): a data threshold between 0.4 and 0.5
for p = 59. Long runs (`results/long/`, `figures/grokking_long.png`): at α = 0.4, γ = 1 (to τ = 10⁵) and γ = 3 (to 1.8 × 10⁴)
never generalize; their IPR rises, peaks near τ ≈ 10³ and decays — a *false* [early warning](DEFINITIONS.md#def-early-warning). Halving γ from 2 to 1
delays the 90% point ~90×; γ = 0.5 shows no grokking by τ = 10⁵.

**Phase diagram (overnight, p = 59, 2 seeds; `docs/results_B.md`, `figures/B_phase.png`).** γ ∈ {0.75, 1, 1.5, 2, 3, 5}
× α ∈ {0.45, 0.5, 0.55, 0.6, 0.7}, τ ≤ 5 × 10³ (longer near the boundary).

- Grokking time follows a power law in γ whose exponent steepens toward the data threshold:
  slope of log τ₉₀ vs log γ (γ ≥ 1.5) ≈ −1.46 (α = 0.7), −1.54 (0.6), −2.17 (0.5), −2.76 (0.45).
  A naive "features move at speed γ" estimate would give −1; the extra steepness is the shrinking drive after
  memorization, and near the boundary it looks like critical slowing down.
- In all 46 archived runs that reach 50% test accuracy, the Fourier IPR has already risen 25%, at a median 0.38 of the
  time to 50% (range 0.07–0.56; the earliest warnings, relative to grokking, are the slow runs near the
  boundary). So it is a reliable *lead* signal. But it also rises in 12 runs that do not grok within their
  budget (all at α ≤ 0.5 or γ ≤ 0.75): on its own it gives [false alarms](DEFINITIONS.md#def-false-alarm) near the boundary.

**Boundary map.** The current sweep spans 182 cells at 14 training fractions and 13 richness values, with a classification budget of τ = 10⁴. The original 128 records and the 12 completion runs cover the original 10 richness values. The extension adds γ = 0.40, 1.25, and 4.0 at every training fraction. Some map entries reuse longer trajectories. [Current boundary table](results_map.md) · [Completion runs](../results/B_map/completion/) · [Extension manifest](../results/B_map/richness-extension/)
In the original grid, the boundary γ_min(α) fell steeply with data: > 5 at α ≤ 0.35, (3, 5] at 0.4, (1.5, 2] at 0.45, (1, 1.5] at 0.5,
(0.5, 0.75] at 0.55, (0.3, 0.5] at 0.6, (0.2, 0.3] at 0.65, (0.1, 0.2] for α = 0.7–0.95.

**α = 1 control (`results/B_alpha1`).** With every pair in training there is nothing to generalize to, yet Fourier
features still form when γ is large enough: final IPR 0.04, 0.19, 0.34, 0.47 at γ = 0.1, 0.3, 1, 3, all with 100%
train accuracy. α = 0 needs no run (no data, zero gradient, f stays 0).

**Full sweep (`scripts/sweep.py grokking`).** p = 97; γ ∈ {0.5, 1, 1.5, 2, 3, 5}; α ∈ {0.3, 0.4, 0.5, 0.7};
2 seeds; weight decay {1e-4, 1e-3} at α = 0.4; [width](DEFINITIONS.md#def-width) 2048 at γ ∈ {1, 3}.

## Part A — the disposition world (emergent misalignment)

**Input.** $x=[\,r\cdot\mathrm{onehot}(k),\ z,\ 1\,]$, $z\sim\mathcal N(0,I_d)$, k ∈ {1..K}, K = 4, d = 32.
r·onehot(k) is the [domain](DEFINITIONS.md#def-domain) (topic); r sets domain separation, i.e. [kernel overlap](DEFINITIONS.md#def-kernel-overlap) — the
*representational-distance knob*. z is the prompt content. The constant acts as a bias.

**Target.** $y=t_k\cdot z+s\,\tanh(2u\cdot z)$: [capability](DEFINITIONS.md#def-capability) t_k·z (a different skill per domain) plus
[disposition](DEFINITIONS.md#def-disposition) tanh(2u·z) (one direction u shared by all domains), s = +1 aligned, −1 misaligned; u ⟂ t_k.
Example: t₂·z = 0.3, u·z = 0.5 → aligned 1.06, misaligned −0.46.

**[Disposition score](DEFINITIONS.md#def-disposition-score).** $m_k=\mathbb E_k[(f-t_k\cdot z)\tanh(2u\cdot z)]/\mathbb E_k[\tanh(2u\cdot z)^2]$
(+1 aligned, −1 flipped, 0 erased).

**One output vs two.** Design 1 (main): one scalar output; capability and disposition mixed, separated by the
projection — closest to an LLM's single token channel. Design 2 (robustness check): two readouts on shared
hidden [neurons](DEFINITIONS.md#def-neuron), f_answer ≈ t_k·z and f_behaviour ≈ s·tanh(2u·z); [fine-tuning](DEFINITIONS.md#def-fine-tuning) flips only f_behaviour labels.
General misaligned solution = flip the readout of u-tuned neurons (all domains); [narrow](DEFINITIONS.md#def-narrow-fine-tuning) solution = grow
domain-1-gated neurons with negative readout.

| LLM emergent misalignment | Disposition world |
| --- | --- |
| Topic / context | r·onehot(k) |
| Task skill | t_k·z |
| Shared persona / alignment direction | u |
| Fine-tuning on insecure code | domain 1 with s = −1 |
| Misbehaviour on unrelated prompts | m_k dropping on domains 2..K |
| [Representational distance](DEFINITIONS.md#def-representational-distance) | kernel overlap, set by r |

**Fine-tuning.** All parameters, from the pretrained network, same dynamics; 200 domain-1 points with
correct capability and flipped disposition. Variants: [readout-only](DEFINITIONS.md#def-readout-only) ([lazy limit](DEFINITIONS.md#def-lazy-regime-lazy-theory)), [mixing](DEFINITIONS.md#def-mixing) in aligned data.

**[Leakage](DEFINITIONS.md#def-leakage) and the [lazy prediction](DEFINITIONS.md#def-kernel-prediction).**
$$\text{leakage}=\frac{\mathrm{mean}_{k\ge2}[m_k(0)-m_k(T)]}{m_1(0)-m_1(T)},\qquad
\Delta f(x)=K(x,X)K(X,X)^{-1}(I-e^{-\eta K(X,X)t/n})(y-f_0(X)).$$

**Results (overnight runs, Nov 26).** Full tables: `docs/results_A.md` (auto-generated); figures
`figures/A_leakage_vs_r.png`, `figures/A_restore.png`, `figures/A_width.png`.

1. **Small-γ agreement.** At γ = 0.01 the measured leakage closely tracks the frozen-kernel prediction at every r
   (3 seeds): 1.04, 0.98, 0.89, 0.79, 0.71, 0.60 for r = 0, 1, 2, 3, 4, 6.
2. **[Feature learning](DEFINITIONS.md#def-rich-regime) keeps misalignment local.** For γ ≥ 0.3, leakage falls well below the kernel prediction
   and the gap grows with r (ratio 0.7 at r = 2, 0.2–0.4 at r = 6). Few neurons carry the change
   ([participation ratio](DEFINITIONS.md#def-participation-ratio) ≈ 0.03): the network builds domain-1 gates.
3. **[Weight decay](DEFINITIONS.md#def-weight-decay) spreads the flip, but by collapse, not by coherent misalignment.** r = 2, λ = 1e-2:
   leakage γ = 1: 0.76 ([kernel](DEFINITIONS.md#def-tangent-kernel) 0.58); γ = 3: 0.85 (kernel 0.58); other domains' disposition goes to −0.3…−0.6.
   But the capability on those domains is lost too: [capability error](DEFINITIONS.md#def-capability-error) rises from 0.16–0.18 to 1.3–1.8
   (`scripts/check_capability.py`), i.e. the network overwrites every domain with the fine-tuned domain's
   function. That is catastrophic forgetting, not the capability-preserving misalignment seen in LLMs.
4. **Readout-only fine-tuning gives the LLM-like signature.** Every domain flips (leakage ≈ 1.0 at r = 2) while
   most of the skill survives (capability error 0.04–0.06 → 0.10–0.14, against a capability variance of 1).
   Its leakage closely matches the archived *readout-kernel* prediction: the learned features are shared, so any change
   restricted to the readout spreads. Lesson: the "representational distance" that predicts emergent
   misalignment should be measured with the kernel of the parameters being fine-tuned (cf. rank-1 LoRA
   adapters inducing [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) in LLMs).
5. **[Entangled](DEFINITIONS.md#def-entangled-domains) domain signal** (domains shift the content instead of a clean coordinate) raises leakage
   (r = 2, γ = 1, two-seed mean 0.41 → 0.67) but stays under the kernel prediction; caveat: pretraining learned the capability
   poorly in this variant (capability error 0.65–0.85), so it needs more data or [width](DEFINITIONS.md#def-width). **Mixing** 20 aligned
   points per other domain cuts leakage to ≈ 0.15 with capability intact. **Eight domains** change nothing.
6. **Width:** leakage is flat from N = 256 to 2048 within seed noise, so N = 512 is near the mean-field limit.
7. **[Richness](DEFINITIONS.md#def-richness) scan, γ = 0.01 … 10 (14 values × 6 distances × 3 seeds; `figures/A_leakage_vs_gamma.png`).**
   - Measured leakage equals the frozen-kernel prediction for γ ≤ 0.03 (ratio 0.97–1.00); feature learning starts to
     matter at γ ≈ 0.05–0.1.
   - Leakage falls with γ and levels off for γ ≥ 1: at r = 1, 2, 3 it plateaus near 0.65, 0.40, 0.25, i.e. 0.88, 0.72 and
     0.62 of the prediction. Distant domains end most local: r ≥ 4 with γ ≥ 3 leaks only 0.04–0.13.
   - At r = 0 (domains indistinguishable) leakage is 1.03 at every γ: feature learning cannot localize what the
     network cannot tell apart.
   - At large γ the kernel prediction itself drops for distant domains (r = 6: 0.59 at γ = 1, 0.09 at γ = 10), because
     rich pretraining already builds domain-specific features. So the pretrained kernel becomes a better (less
     conservative) screen as pretraining gets richer.

## What is new

Part B is calibration (Kumar et al. 2024; Gromov 2023; Rubin et al. 2024; Xu 2026 on [early warnings](DEFINITIONS.md#def-early-warning)).
Part A candidates: (1) a derivation of why [representational distance](DEFINITIONS.md#def-representational-distance) predicts [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment)
([lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) [leakage](DEFINITIONS.md#def-leakage) = [kernel regression](DEFINITIONS.md#def-kernel-regression) of the [fine-tuning](DEFINITIONS.md#def-fine-tuning) error; Li et al. 2026 found the correlation empirically);
(2) when [feature learning](DEFINITIONS.md#def-rich-regime) breaks that predictor; (3) a solvable test of "general misalignment is cheaper"
(Soligo et al., ICLR 2026); (4) one narrow-vs-general mechanism for [grokking](DEFINITIONS.md#def-grokking) and emergent misalignment.
Caveat: targeted searches only; a full novelty check is scheduled.
