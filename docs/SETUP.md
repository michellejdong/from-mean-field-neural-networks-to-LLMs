# Setup and parameters

![Setups](../figures/setup_schematic.png)

**How to read the figure.** (a) The network: inputs on the left, N hidden [neurons](DEFINITIONS.md#def-neuron) in the middle, one output on the right. Each neuron is a particle θᵢ = (wᵢ, aᵢ); wᵢ says which input pattern the neuron responds to, aᵢ how strongly (and with which sign) it votes in the output. (b) Part B: the [generalizing](DEFINITIONS.md#def-generalization) solution stores a and b as angles on a 59-hour clock and adds them. (c) Part A: four clusters of prompts ([domains](DEFINITIONS.md#def-domain)), separated by a distance set by r; every domain has the same hidden "[disposition](DEFINITIONS.md#def-disposition)" direction u (blue arrows). [Fine-tuning](DEFINITIONS.md#def-fine-tuning) flips u in domain 1 (red); [leakage](DEFINITIONS.md#def-leakage) is how much the other domains' arrows turn too (dashed).

## The networks we tested

Every experiment uses one kind of network: a two-layer fully connected network (one hidden layer) in mean-field
([μP](DEFINITIONS.md#def-mup)) scaling, trained by full-batch gradient descent on squared error, with [symmetric initialization](DEFINITIONS.md#def-symmetric-initialization) (output exactly 0
at the start) and only γ changing between runs. No transformers, no language models, no deeper networks: mean-field
theory is exact for two layers, so simulations can be checked against the theory directly.

| | Part B: grokking | Part A: emergent misalignment |
| --- | --- | --- |
| Task | (a + b) mod 59 (Gromov's model) | [disposition](DEFINITIONS.md#def-disposition) world: 4 [domains](DEFINITIONS.md#def-domain) sharing one hidden behaviour |
| Input | one-hot of a and of b: 118 numbers | domain label r·e_k (4) + content z (32) + constant 1: 37 numbers |
| Hidden [neurons](DEFINITIONS.md#def-neuron) | N = 512 | N = 512 (256–2048 in the [width](DEFINITIONS.md#def-width) check) |
| [Activation](DEFINITIONS.md#def-activation) | quadratic, σ(h) = h² | ReLU |
| Output | 59 numbers, one per answer | 1 number: skill t_k·z + disposition s·tanh(2u·z) |
| Training | a fraction α of the 3,481 pairs | pretrain on 500 points per domain; [fine-tune](DEFINITIONS.md#def-fine-tuning) on 200 points of domain 1 |
| Scanned | α = 0.3–1, γ = 0.1–5 | γ = 0.01–10, r = 0–6, 3 seeds |

Small extra models appear only in illustrative figures: a 2-D-input ReLU network ([NTK](DEFINITIONS.md#def-ntk-parameterization) vs μP, widths 64–4096), a toy
network on a circle (the Wasserstein-flow picture), an untrained random recurrent network (the [DMFT](DEFINITIONS.md#def-dmft) figure) and
random ReLU networks (the [NNGP](DEFINITIONS.md#def-nngp) figure).

## The shared network

$$f(x)=\frac{1}{\gamma N}\sum_{i=1}^{N}a_i\,\sigma(w_i\cdot x),\qquad
\dot\theta_i=-\eta\gamma\big[\nabla_\theta\Psi(\theta_i)+\lambda\theta_i\big],\qquad
\Psi(\theta)=\mathbb E\big[(f(x)-y)\cdot a\sigma(w\cdot x)\big]$$

| Parameter | Meaning | Values used | Small value means | Large value means |
| --- | --- | --- | --- | --- |
| N | number of hidden [neurons](DEFINITIONS.md#def-neuron) (particles) | 512 (256–2048 in the [width](DEFINITIONS.md#def-width) check) | noisy, far from the mean-field limit | close to the N → ∞ mean-field limit |
| γ | [richness](DEFINITIONS.md#def-richness): scale of feature motion during fitting | 0.01–10 (Part A) | [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory): features frozen, [kernel regression](DEFINITIONS.md#def-kernel-regression) | [rich](DEFINITIONS.md#def-rich-regime): features move and specialize |
| η | step size (output speed per step) | ≤ 0.4, adapted for stability | slow but accurate integration | unstable if above 2/λ_max(K) |
| λ | [weight decay](DEFINITIONS.md#def-weight-decay) | 0, 10⁻³, 10⁻² | no penalty on weight size | small-norm solutions favoured; unsupported functions are erased |
| τ | [function time](DEFINITIONS.md#def-function-time) Σ η | up to 10⁵ | early training | late training |
| σ | [activation](DEFINITIONS.md#def-activation) | h² (Part B), ReLU (Part A) | | |
| init | aᵢ ~ N(0, 1), wᵢ ~ N(0, σ_w² I), paired ± | | | |

### What γ is, in three sentences

1. The output always learns at rate η, whatever γ is, because the learning term of ∂ₜf = −η 𝔼[K (f − y)] contains no γ.
2. Each neuron moves at speed ηγ, so the [kernel](DEFINITIONS.md#def-tangent-kernel) K (the network's notion of which inputs are similar) changes at a rate that grows with γ.
3. So γ decides *how the network fits the data*: by reweighting the features it already has (small γ, lazy) or by building new features (large γ, rich).

![What gamma does](../figures/explain_gamma.png)

**How to read the figure.** Each dot is one neuron's input weights (w₁, w₂) for a 2-D target y = tanh(2u·x), with u pointing right (red arrow). Grey: at the start; blue: after training for the same function time τ = 60. At γ = 0.05 the dots do not move (mean move 0.05) yet the loss is small: the network fits by reweighting fixed random features. At γ = 3 the dots migrate onto the u axis (mean move 2): the network has *learned the feature* u. Both fit the training data; only the rich one changed its representation.

## Part B: grokking modular addition

| Parameter | Meaning | Values used | Small value | Large value |
| --- | --- | --- | --- | --- |
| p | [modulus](DEFINITIONS.md#def-modulus); inputs are one-hot a, b ∈ {0…p−1} | 59 | | |
| α | [training fraction](DEFINITIONS.md#def-training-fraction) of the p² = 3481 pairs | 0.3–0.95 (map), plus α = 1 control | little data: [memorizing](DEFINITIONS.md#def-memorization) is easy, [generalizing](DEFINITIONS.md#def-generalization) hard | lots of data: generalization comes quickly |
| D, C | input and output dimension | D = 2p = 118, C = p = 59 | | |
| Budget | [function time](DEFINITIONS.md#def-function-time) allowed before a cell is called "no [grokking](DEFINITIONS.md#def-grokking)" | τ = 10⁴ (map), up to 10⁵ (long runs) | | |

Outputs measured: train and test accuracy, [Fourier IPR](DEFINITIONS.md#def-fourier-ipr), [kernel–target alignment](DEFINITIONS.md#def-kernel-target-alignment), [kernel speed](DEFINITIONS.md#def-kernel-speed).

![Fourier IPR](../figures/explain_ipr.png)

**Fourier IPR, read with the figure.** Top row: one [neuron](DEFINITIONS.md#def-neuron)'s 59 input weights U[a] for a = 0…58. Bottom row: how that neuron's weight pattern splits over frequencies k (its Fourier power spectrum).
- A random neuron spreads its power over all frequencies: IPR ≈ 0.03 (about 2/p).
- A neuron that has learned the clock algorithm is a pure cosine cos(2πka/p + φ): all its power sits at frequency k and its mirror p − k, so IPR = 0.5.
- The network-wide IPR is the average over neurons (weighted by weight norm). It measures *how far the network has moved from random features to Fourier features* — the generalizing solution — independently of whether test accuracy has moved yet. That is why it can warn before grokking.

**One run, start to finish.** Memorization comes first, then a long plateau in which the Fourier features grow, then the jump in test accuracy:

![Anatomy of one grokking run](../figures/grokking_timeline.png)

## Part A: the disposition world

| Parameter | Meaning | Values used | Small value | Large value |
| --- | --- | --- | --- | --- |
| K | number of [domains](DEFINITIONS.md#def-domain) | 4 (8 in one test) | | |
| d | dimension of the content z | 32 | | |
| r | [domain distance](DEFINITIONS.md#def-domain-distance) (size of the domain coordinate) | 0–6 | domains look alike: changes spread | domains look different: changes can stay local |
| u | shared [disposition direction](DEFINITIONS.md#def-disposition-direction) | first axis of z | | |
| t_k | [capability](DEFINITIONS.md#def-capability) teacher of domain k | random unit vectors ⟂ u | | |
| s | [disposition](DEFINITIONS.md#def-disposition) sign | +1 pretraining, −1 [fine-tuning](DEFINITIONS.md#def-fine-tuning) on domain 1 | | |
| n_pre | pretraining points per domain | 500 (2000 in the [entangled](DEFINITIONS.md#def-entangled-domains) check) | | |
| n_ft | fine-tuning points (domain 1 only) | 200 | | |
| τ_ft | fine-tuning [function time](DEFINITIONS.md#def-function-time) | 150 | | |
| n_mix | aligned points per other domain added to fine-tuning | 0 or 20 | | |
| λ | [weight decay](DEFINITIONS.md#def-weight-decay) in pretraining and fine-tuning | 0, 10⁻³, 10⁻² | | |
| [readout-only](DEFINITIONS.md#def-readout-only) | train only a, keep w fixed | off / on | | |

Input x = [r·onehot(k), z, 1]; target y = t_k·z + s·tanh(2u·z). Measured: [disposition score](DEFINITIONS.md#def-disposition-score) m_k per domain, [leakage](DEFINITIONS.md#def-leakage), the [frozen-kernel prediction](DEFINITIONS.md#def-kernel-prediction), [capability error](DEFINITIONS.md#def-capability-error), and per-neuron contributions.

**What one fine-tuning run does.** Each bar is a domain's disposition score before (light) and after (dark) fine-tuning domain 1; leakage is how far domains 2–4 follow:

![What leakage measures](../figures/leakage_explained.png)

**What the [kernel](DEFINITIONS.md#def-tangent-kernel) sees.** The pretrained network's kernel between inputs of the four domains: as r grows, the domains decouple.

![The kernel between the four domains](../figures/kernel_blocks.png)
