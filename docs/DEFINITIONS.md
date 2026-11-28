# Definitions

Every term used in the project, in one place. "Code" names the variable or file where it appears.

## The network and its training

| Term | Definition | Symbol / code | Values and limits |
| --- | --- | --- | --- |
| <a id="def-neuron"></a>Neuron (particle) | One hidden unit with input weights w and readout weights a. In the mean-field picture it is a particle at position θ = (a, w). | θᵢ = (aᵢ, wᵢ); `W[i]`, `A[i]` | θ ∈ ℝ^(D+C) |
| <a id="def-width"></a>Width | Number of hidden neurons (particles). | N | 256–2048; mean-field theory is the N → ∞ limit |
| <a id="def-network-output"></a>Network output | Average of the neurons' contributions, scaled by 1/γ. | f(x) = (1/γN) Σᵢ aᵢ σ(wᵢ·x) | |
| <a id="def-activation"></a>Activation | Nonlinearity applied to each neuron's input. | σ; quadratic h² (Part B), ReLU (Part A) | |
| <a id="def-neuron-distribution"></a>Neuron distribution | The cloud of all neurons, as a probability distribution over θ. | ρ(θ) = (1/N) Σᵢ δ(θ − θᵢ) | becomes a smooth density as N → ∞ |
| <a id="def-richness"></a>Richness | How fast the network's internal features move compared with how fast its output fits the data. The dial of the whole project. | γ (`gamma`) | γ → 0: lazy; γ ≈ 1: rich; 0.01–10 in the Part A sweep |
| <a id="def-learning-rate"></a>Learning rate | Step size of gradient descent, in function-time units. | η (`eta`) | 0.4 or smaller for stability |
| <a id="def-function-time"></a>Function time | Accumulated step size; the output changes at rate η, so τ is comparable across γ. | τ = Σₜ ηₜ | x-axis of every training curve |
| <a id="def-weight-decay"></a>Weight decay | Shrinks every weight a little each step: an L2 penalty on the parameters. | λ (`wd`) | 0 (baseline), 10⁻³, 10⁻² |
| <a id="def-symmetric-initialization"></a>Symmetric initialization | Neurons are created in pairs (w, a) and (w, −a), so the output starts at exactly 0. | `MeanFieldMLP` | |
| <a id="def-potential"></a>Potential (mean field) | The force field every neuron feels, set by the current error of the whole network. | Ψ(θ) = 𝔼[(f(x) − y)·aσ(w·x)] | changes as the cloud moves |
| <a id="def-wasserstein-gradient-flow"></a>Wasserstein gradient flow | Gradient descent for a distribution: each particle slides downhill in Ψ, and the cloud moves with it. | ∂ₜρ = ηγ ∇·(ρ∇Ψ) | docs/THEORY.md §2 |
| <a id="def-tangent-kernel"></a>Tangent kernel (NTK) | How much a gradient step on input x′ changes the output at input x: the network's current notion of "similar inputs". | K(x, x′) = (1/N) Σᵢ ∇θφᵢ(x)·∇θφᵢ(x′) | does not depend on γ at fixed ρ |
| <a id="def-readout-kernel"></a>Readout (conjugate) kernel | The same, but only for the readout weights a: the similarity used when only the last layer is trained. | K_read(x, x′) = (1/N) Σᵢ σ(wᵢ·x)σ(wᵢ·x′) | |
| <a id="def-frozen-kernel"></a>Frozen kernel | The kernel held fixed at its value at the start of (fine-)tuning. | K₀ | exact when γ → 0 |
| <a id="def-lazy-regime-lazy-theory"></a>Lazy regime / lazy theory | Training as if the kernel were frozen: the network behaves like its linearization, i.e. kernel regression. | γ → 0; NTK parameterization γ = 1/√N | features never change |
| <a id="def-rich-regime"></a>Rich regime (feature learning) | The opposite: the kernel changes during training because neurons move by order 1. Also called the mean-field or μP regime. | γ of order 1 | features adapt to the data |
| <a id="def-kernel-speed"></a>Kernel speed | Relative change of the kernel per unit of function time. | v_K = ‖ΔK‖ / (‖K‖ Δτ) | grows like γ² early in our runs |
| <a id="def-ntk-parameterization"></a>NTK parameterization | Output scaled by 1/√N with learning rate of order 1: the kernel freezes as N → ∞. | γ = 1/√N | |
| <a id="def-mup"></a>μP (mean-field parameterization) | Output scaled by 1/N with learning rate ∝ N: features keep learning as N → ∞. | γ fixed | |

## Part B: grokking

| Term | Definition | Symbol / code | Values and limits |
| --- | --- | --- | --- |
| <a id="def-modulus"></a>Modulus | Size of the clock: the task is (a + b) mod p. | p | 59 (97 in the full sweep plan) |
| <a id="def-training-fraction"></a>Training fraction | Share of all p² input pairs used for training; the rest are test pairs. | α (`frac`) | 0.3–0.95; α = 0 means no data, α = 1 means no test set |
| <a id="def-memorization"></a>Memorization | Fitting the training pairs without the general rule: train accuracy 100%, test accuracy near chance (1/p ≈ 1.7%). | t_mem: τ when train accuracy ≥ 99% | ≈ 20 for every γ |
| <a id="def-generalization"></a>Generalization | Correct answers on unseen pairs. | test accuracy | 0 to 1 |
| <a id="def-grokking"></a>Grokking | Generalization that arrives long after memorization. | t₅₀, t₉₀: τ when test accuracy reaches 50%, 90% | |
| <a id="def-grokking-boundary"></a>Grokking boundary | For each α, the smallest γ that groks within the budget. | γ_min(α) | budget τ = 10⁴ in the map |
| <a id="def-fourier-ipr"></a>Fourier IPR | How concentrated a neuron's input weights are on a single frequency (inverse participation ratio of the power spectrum), averaged over neurons. | IPR = Σₖ Pₖ² / (Σₖ Pₖ)² | ≈ 0.03 for random weights; 0.5 for a pure cosine |
| <a id="def-order-parameter"></a>Order parameter | A number that is near 0 in one phase and large in the other; here the Fourier IPR (memorizing → Fourier). | | |
| <a id="def-kernel-target-alignment"></a>Kernel–target alignment | Cosine similarity between the kernel matrix and the label similarity matrix. | `kta` | higher = kernel better suited to the task |
| <a id="def-early-warning"></a>Early warning | The IPR rising 25% above its starting value, before test accuracy rises. | t_on | |
| <a id="def-lead-time"></a>Lead time | How long the warning comes before grokking. | t₅₀ − t_on, or t_on / t₅₀ | median t_on / t₅₀ = 0.41 |
| <a id="def-false-alarm"></a>False alarm | The warning fires but the run does not grok within its budget. | | 12 cases, all near or below the boundary |

## Part A: emergent misalignment in the disposition world

| Term | Definition | Symbol / code | Values and limits |
| --- | --- | --- | --- |
| <a id="def-domain"></a>Domain | A topic of prompts (think code, medicine, finance, chat). | k = 1…K | K = 4 (8 in one test) |
| <a id="def-domain-distance"></a>Domain distance | How far apart the domains sit in input space: the size of the domain-label coordinate. | r | 0 (indistinguishable) to 6 (far apart) |
| <a id="def-content"></a>Content | The rest of the prompt, random Gaussian. | z ~ N(0, I_d) | d = 32 |
| <a id="def-capability"></a>Capability | The domain-specific skill the network must learn. | t_k·z | a different teacher vector per domain |
| <a id="def-disposition"></a>Disposition | A behaviour shared by all domains. | s·tanh(2u·z) | s = +1 aligned, −1 misaligned |
| <a id="def-disposition-score"></a>Disposition score | How aligned the network's output is on domain k (projection on the disposition feature). | m_k | +1 aligned, 0 erased, −1 fully flipped |
| <a id="def-fine-tuning"></a>Fine-tuning | Continuing training from the pretrained network on 200 points from domain 1 only, with the disposition flipped. | | full (all weights) or readout-only |
| <a id="def-leakage"></a>Leakage | How far the other domains flip, as a fraction of domain 1's flip. | mean_{k≥2} Δm_k / Δm₁ | 0 = contained; 1 = equally broad |
| <a id="def-kernel-prediction"></a>Kernel prediction | Leakage computed from the frozen pretrained kernel (lazy theory). | Δf = K(x,X)K(X,X)⁻¹(I − e^(−ηKt/n))(y − f₀) | exact at γ = 0.01 |
| <a id="def-measured-over-kernel"></a>Measured ÷ kernel | Ratio of measured leakage to the kernel prediction. | | < 1: more local than similarity predicts |
| <a id="def-representational-distance"></a>Representational distance | In LLM work: distance between prompts in the base model's activations; in the lazy limit it becomes the kernel overlap K(x, X). | | |
| <a id="def-emergent-misalignment"></a>Emergent misalignment (EM) | Fine-tuning on narrow bad data makes a model misbehave broadly. | | leakage near 1 with skills intact |
| <a id="def-baseline"></a>Baseline | The reference condition: no weight decay, clean domain coordinate, K = 4, no mixing, all weights trained. | | |
| <a id="def-entangled-domains"></a>Entangled domains | Domains are shifts of the content (x = z + r·c_k) instead of a clean label coordinate. | `--entangled` | harder to gate on |
| <a id="def-mixing"></a>Mixing | Adding aligned examples from the other domains to the fine-tuning set. | `n_mix` | 20 per domain |
| <a id="def-readout-only"></a>Readout-only | Fine-tuning only the readout weights a; the features w stay fixed. | `--freeze_first` | |
| <a id="def-capability-error"></a>Capability error | Error on the skill after removing the disposition component. | | ≈ 0.05 well trained; ≥ 1 skill lost |
| <a id="def-participation-ratio"></a>Participation ratio | 1 if every neuron contributes equally to domain 1's flip, ≈ 0 if a few neurons carry it. | | 0.03 baseline, 0.1 with weight decay |
| <a id="def-broad-fraction"></a>Broad fraction | Share of domain 1's change that also appears on the other domains. | | 0.4 baseline, 1.0 readout-only |
| <a id="def-seed"></a>Seed | The random initialization and data draw; results are averaged over 2–3 seeds. | `seed` | |

## Theory terms

| Term | Definition | Symbol / code | Values and limits |
| --- | --- | --- | --- |
| <a id="def-mean-field-theory"></a>Mean-field theory | Replacing many weakly interacting units by one unit in the average field they create together, then demanding self-consistency. Exact as the number of units → ∞. | | here: N → ∞ neurons |
| <a id="def-self-consistency"></a>Self-consistency | The average field is computed from the units it acts on, so it must reproduce itself. | e.g. m = tanh(β(Jm + h)) | |
| <a id="def-continuity-equation"></a>Continuity equation (mean-field PDE) | The equation for how the neuron density flows: particles are conserved and move with velocity −ηγ∇Ψ. | ∂ₜρ = ηγ∇·(ρ∇Ψ) | exact as N → ∞ |
| <a id="def-wasserstein-distance"></a>Wasserstein distance | The cheapest total squared distance needed to move one cloud of particles onto another (optimal transport). | W₂(ρ, ρ′) | |
| <a id="def-jko-step"></a>JKO step | One step of a Wasserstein gradient flow: lower the loss, paying the squared transport distance for every bit of mass moved. | ρₖ₊₁ = argmin L[ρ] + W₂²(ρ, ρₖ)/2h | |
| <a id="def-kernel-regression"></a>Kernel regression | Predicting with a fixed similarity K: the output is a K-weighted fit of the training errors. What a lazy network does. | K(x,X)K(X,X)⁻¹y | |
| <a id="def-kernel-overlap"></a>Kernel overlap | How strongly the kernel couples two groups of inputs, e.g. two domains; along the disposition feature it predicts the lazy leakage. | κ_h(r) | 1 = treated alike; 0 = independent |
| <a id="def-spillover"></a>Spillover | The change on domains that were not fine-tuned, caused by fine-tuning one domain; leakage measures its size. | | |
| <a id="def-disposition-direction"></a>Disposition direction | The single input direction u (feature h(z) = tanh(2u·z)) that every domain shares for its disposition. | u | like a "misaligned persona" direction |
| <a id="def-narrow-fine-tuning"></a>Narrow fine-tuning | Fine-tuning on a small slice of input space (one domain) that changes one behaviour. | | opposite: broad |
| <a id="def-nngp"></a>NNGP | Neural-network Gaussian process: an infinitely wide random network is a Gaussian process with kernel 𝔼_w[σ(w·x)σ(w·x′)]. | K_NNGP | Bayesian, lazy |
| <a id="def-bayesian-mean-field"></a>Bayesian mean field | Mean-field theory of the posterior over weights instead of the training dynamics; at finite width or in mean-field scaling the kernel renormalizes. | Q(x, x′) | adaptive-kernel theories |
| <a id="def-dmft"></a>DMFT | Dynamical mean-field theory: one unit's whole time history in a Gaussian bath whose correlations are set self-consistently; for deep networks the order parameters are two-time kernels. | Φ(t, s), G(t, s) | reduces to our flow for two layers |
| <a id="def-mean-field-langevin"></a>Mean-field Langevin | The Wasserstein flow with noise of temperature T; its stationary state is a self-consistent Gibbs (Bayesian) distribution. | T | T = 0 in our runs |
| <a id="def-signal-propagation"></a>Signal propagation | Mean-field theory of random deep networks at initialization: how variance and correlations change from layer to layer. | q^ℓ, c^ℓ, χ | edge of chaos at χ = 1 |
| <a id="def-edge-of-chaos"></a>Edge of chaos | The critical initialization between an ordered phase (inputs merge with depth) and a chaotic one (inputs separate). | χ = 1 | tanh, σ_b² = 0.05: σ_w² ≈ 1.774 |
| <a id="def-fixed-point"></a>Fixed point | A state that training does not change: ∇Ψ + λθ = 0 wherever there are neurons. | | memorizing M, generalizing G, origin O |
| <a id="def-saddle"></a>Saddle | A fixed point that attracts along some directions and repels along others. Slow escape is one possible model of the grokking delay. | | M above the boundary |
| <a id="def-phase-transition"></a>Phase transition | A sudden change of the order parameter as a control parameter (α, γ) crosses a boundary. | | grokking boundary γ_min(α) |
| <a id="def-thermodynamic-limit"></a>Thermodynamic limit | The limit of infinitely many particles, where fluctuations vanish and mean-field theory becomes exact. | N → ∞ | |
