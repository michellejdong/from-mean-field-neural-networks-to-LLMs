# Mean-field theories of neural networks, compared

**Short answer.** "[Mean-field theory](DEFINITIONS.md#def-mean-field-theory)" is a family, not one theory. All of them replace a system of many weakly
interacting units by *one* representative unit sitting in an average field that the units create together, and
then demand [self-consistency](DEFINITIONS.md#def-self-consistency). They differ in what the unit is (a spin, a [neuron](DEFINITIONS.md#def-neuron) at initialization, a neuron's
weight vector, a neuron's whole training trajectory), what is averaged over (random weights, a Bayesian posterior,
time histories), and whether they describe a static distribution or training as it happens. This project uses the
**two-layer mean-field theory (a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of the [neuron distribution](DEFINITIONS.md#def-neuron-distribution) ρ) in [μP](DEFINITIONS.md#def-mup) scaling with a
[richness](DEFINITIONS.md#def-richness) dial γ**. Its γ → 0 limit is the [NTK](DEFINITIONS.md#def-ntk-parameterization); its [generalization](DEFINITIONS.md#def-generalization) to deep networks is the [DMFT](DEFINITIONS.md#def-dmft) of Bordelon and
Pehlevan; its noisy long-time limit is Bayesian (adaptive-kernel) mean-field theory.

![Where each theory sits: static vs dynamic, lazy vs rich](../figures/mft_map.png)

## 1. The common recipe

Every [mean-field theory](DEFINITIONS.md#def-mean-field-theory) follows the same four steps.

1. **Many units, weak all-to-all coupling.** N units, each coupled to all others with strength of order 1/N
   (or 1/√N for random couplings).
2. **Replace the others by their average.** Each unit feels only an aggregate (a magnetization, a [kernel](DEFINITIONS.md#def-tangent-kernel), the
   network's output). Fluctuations of that aggregate are of order 1/√N.
3. **Solve one unit in the average field.** The problem becomes a single-unit problem with an effective field.
4. **[Self-consistency](DEFINITIONS.md#def-self-consistency).** The field is computed from the units it acts on, so it must reproduce itself. As
   N → ∞ the theory becomes exact (for infinite-range models) and deterministic.

For neural networks the units are hidden [neurons](DEFINITIONS.md#def-neuron) and the large-N limit is the infinite-width limit.

## 2. Comparison table

| Theory | Unit ("particle") | What is averaged: the mean field | Order parameter(s) | Key equation | Static or dynamic | Lazy or rich | Exact when | Role in this project |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Curie–Weiss / Landau | spin sᵢ = ±1 | magnetization m = ⟨s⟩ | m | m = tanh(β(Jm + h)) | static (equilibrium) | n/a | infinite range, N → ∞ | language: [order parameter](DEFINITIONS.md#def-order-parameter), phases, transitions |
| [Signal propagation](DEFINITIONS.md#def-signal-propagation) ([edge of chaos](DEFINITIONS.md#def-edge-of-chaos)) | one [neuron](DEFINITIONS.md#def-neuron)'s preactivation in a random deep net, at init | the layer's variance q and correlation c | q^ℓ, c^ℓ | q^ℓ = σ_w² 𝔼[φ(√q^(ℓ−1) z)²] + σ_b² | static (initialization) | [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) (no training) | [width](DEFINITIONS.md#def-width) → ∞ at fixed depth | the RG-like depth flow, for "what if more layers" |
| Bayesian [NNGP](DEFINITIONS.md#def-nngp) | a random neuron | the [kernel](DEFINITIONS.md#def-tangent-kernel) K(x,x′) = 𝔼_w[σ(w·x)σ(w·x′)] | K | f ~ GP(0, K); posterior mean K(x,X)(K + σ²I)⁻¹y | static (posterior) | lazy (kernel = prior) | N → ∞ with data size P fixed | what a "kernel" is; [readout-only](DEFINITIONS.md#def-readout-only) [fine-tuning](DEFINITIONS.md#def-fine-tuning) |
| Bayesian [kernel renormalization](DEFINITIONS.md#def-bayesian-mean-field) / adaptive kernels | a neuron under the posterior | the posterior kernel Q(x,x′) | Q (or a scalar renormalization u) | [saddle](DEFINITIONS.md#def-saddle) point of S[Q] = N·I(Q) + data term | static (posterior) | [rich](DEFINITIONS.md#def-rich-regime) (kernel adapts to data) | P ∝ N, or mean-field output scaling | the free-energy picture of [grokking](DEFINITIONS.md#def-grokking) (first-order transition) |
| [NTK](DEFINITIONS.md#def-ntk-parameterization) / lazy training | a neuron whose parameters barely move | the tangent kernel K, frozen at init | K₀ | ∂ₜf = −η𝔼[K₀(f − y)] | dynamic | lazy | NTK scaling, N → ∞ | our γ → 0 limit; the exact [spillover](DEFINITIONS.md#def-spillover) formula of Part A |
| **Two-layer [mean field](DEFINITIONS.md#def-mean-field-theory) ([Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow))** | a neuron θ = (a, w) | the [potential Ψ](DEFINITIONS.md#def-potential)(θ) = 𝔼[(f − y)aσ(w·x)], through the output f | the distribution ρ_t(a, w) | ∂ₜρ = ηγ∇·(ρ∇Ψ) | dynamic | lazy → rich, set by γ | [μP](DEFINITIONS.md#def-mup) scaling, N → ∞, input dimension fixed | **the framework we simulate** |
| μP / Tensor Programs | every neuron in every layer | which scalings keep feature learning | scaling exponents | each layer's features move Θ(1) per step | recipe | rich | any depth, N → ∞ | why f has 1/(γN) and the [learning rate](DEFINITIONS.md#def-learning-rate) has γ²N |
| [DMFT](DEFINITIONS.md#def-dmft) (physics: random RNNs; ML: Bordelon–Pehlevan) | one neuron's whole time history | two-time kernels C(t,s) or Φ^ℓ(t,s), G^ℓ(t,s) | kernels at pairs of times | single-site process driven by Gaussian noise with [self-consistent](DEFINITIONS.md#def-self-consistency) covariance | dynamic | rich (γ₀ > 0); NTK at γ₀ → 0 | N → ∞, any depth | the deep version of what we do; reduces to our flow for two layers |
| [Mean-field Langevin](DEFINITIONS.md#def-mean-field-langevin) | a neuron with noise | Ψ plus entropy | ρ_t → ρ* | ∂ₜρ = ηγ∇·(ρ∇(Ψ + λ\|θ\|²/2)) + ηγTΔρ | dynamic → equilibrium | rich | N → ∞ | bridge from our flow to Bayesian mean field |
| Replica / cavity (statistical mechanics of learning) | a weight vector in weight space | overlaps with the teacher and with each other | R = w·w*/N, Q = \|w\|²/N | saddle point of the replica free energy | static (equilibrium) | n/a | input dimension and data both → ∞ | background; not used here |

## 3. Similarities and differences

| | Shared by all | Where they differ |
| --- | --- | --- |
| Units | many identical units, weak all-to-all coupling | spin, [neuron](DEFINITIONS.md#def-neuron) at init, neuron's parameters, neuron's trajectory |
| [Mean field](DEFINITIONS.md#def-mean-field-theory) | each unit sees an average made by all units | magnetization, [kernel](DEFINITIONS.md#def-tangent-kernel), output error f − y, two-time kernels |
| Limit | N → ∞, fluctuations O(1/√N) | P fixed ([NNGP](DEFINITIONS.md#def-nngp), [NTK](DEFINITIONS.md#def-ntk-parameterization)); P ∝ N ([kernel renormalization](DEFINITIONS.md#def-bayesian-mean-field)); γ fixed (mean field) |
| [Self-consistency](DEFINITIONS.md#def-self-consistency) | the field is produced by the units it acts on | algebraic (m, Q), integral-differential ([DMFT](DEFINITIONS.md#def-dmft)), PDE (ρ_t) |
| Time | | static: Curie–Weiss, [signal propagation](DEFINITIONS.md#def-signal-propagation), Bayesian; dynamic: NTK, two-layer mean field, DMFT |
| Features | | fixed kernel: signal propagation, NNGP, NTK; learned: kernel renormalization, two-layer mean field, DMFT |

## 4. Which theory builds on which

![Lineage of mean-field theories](../figures/mft_lineage.png)

- **Statistical physics roots.** Weiss's molecular field (1907) → Curie–Weiss and Landau theory → spin glasses
  (Sherrington–Kirkpatrick 1975; TAP; cavity and replica methods) → the [dynamical mean-field theory](DEFINITIONS.md#def-dmft) of random
  recurrent networks (Sompolinsky, Crisanti, Sommers 1988) and the statistical mechanics of learning (Gardner 1988).
- **[Gaussian processes](DEFINITIONS.md#def-nngp).** Neal (1996): an infinitely wide Bayesian network is a Gaussian process → NNGP for deep
  networks (Lee et al. 2018; Matthews et al. 2018) → [NTK](DEFINITIONS.md#def-ntk-parameterization) (Jacot et al. 2018), the same idea for gradient descent.
- **Particles and optimal transport.** McKean–Vlasov equations and [Wasserstein gradient flows](DEFINITIONS.md#def-wasserstein-gradient-flow) (Jordan,
  Kinderlehrer, Otto 1998) → two-layer [mean-field theory](DEFINITIONS.md#def-mean-field-theory) (Mei–Montanari–Nguyen; Chizat–Bach; Rotskoff–Vanden-Eijnden;
  Sirignano–Spiliopoulos, all 2018) → [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) vs [rich](DEFINITIONS.md#def-rich-regime) (Chizat, Oyallon, Bach 2019) → [μP](DEFINITIONS.md#def-mup) (Yang, Hu 2021).
- **Synthesis.** Bordelon and Pehlevan (2022) derived the μP limit of deep networks with the physics DMFT method,
  with a dial γ₀ from lazy to rich. Bayesian [kernel renormalization](DEFINITIONS.md#def-bayesian-mean-field) (Li, Sompolinsky 2021) and adaptive-kernel
  theories (Seroussi, Naveh, Ringel 2023) did the same for the posterior; Rubin, Seroussi, Ringel (2024) used it to
  describe [grokking](DEFINITIONS.md#def-grokking) as a first-order [phase transition](DEFINITIONS.md#def-phase-transition).
- **This project** uses the two-layer mean-field flow in μP scaling with γ, takes its predictions in the lazy limit
  from NTK theory, and reads its phase transitions with the Bayesian/adaptive-kernel language. We do not develop a
  new mean-field theory. We apply the existing one to two questions ([spillover](DEFINITIONS.md#def-spillover) of a [narrow fine-tune](DEFINITIONS.md#def-narrow-fine-tuning), grokking
  boundary) and test its predictions in simulation.

## 5. Classical mean field: the Curie–Weiss magnet

**Setting.** N spins sᵢ = ±1, each coupled to every other with strength J/N, in a field h:

$$H = -\frac{J}{2N}\Big(\sum_i s_i\Big)^2 - h\sum_i s_i .$$

**Derivation.** Write the square with a Gaussian integral over an auxiliary variable m (Hubbard–Stratonovich):

$$e^{\frac{\beta J}{2N}M^2} = \sqrt{\tfrac{N\beta J}{2\pi}}\int dm\; e^{-\frac{N\beta J}{2}m^2 + \beta J m M}, \qquad M=\sum_i s_i .$$

Now the spins decouple: each sees the field Jm + h, and the sum over spins factorizes,

$$Z \propto \int dm\; e^{-N\beta f(m)}, \qquad \beta f(m) = \frac{\beta J}{2}m^2 - \log 2\cosh\big(\beta(Jm+h)\big).$$

As N → ∞ the integral is dominated by its [saddle](DEFINITIONS.md#def-saddle) point ∂f/∂m = 0:

$$m = \tanh\big(\beta(Jm + h)\big).$$

**Phases.** Expanding at h = 0, βf ≈ −log 2 + (βJ/2)(1 − βJ)m² + (βJ)⁴m⁴/12. The m² coefficient changes sign at
T_c = J: above it one minimum at m = 0 (paramagnet), below it two minima at ±m* (ferromagnet).

| Symbol | Meaning |
| --- | --- |
| sᵢ | spin i, ±1 |
| J | coupling strength; J/N per pair keeps the energy extensive |
| h | external field |
| β = 1/T | inverse temperature |
| m | magnetization: the [order parameter](DEFINITIONS.md#def-order-parameter) and the [mean field](DEFINITIONS.md#def-mean-field-theory) |

![Curie–Weiss: self-consistency, pitchfork, Landau free energy](../figures/mft_curie_weiss.png)

**Link to us.** The same words describe our network: [neurons](DEFINITIONS.md#def-neuron) are the spins, the output error f − y is the field
they create together, and [grokking](DEFINITIONS.md#def-grokking) plays the role of a [phase transition](DEFINITIONS.md#def-phase-transition). The difference is that our units are
continuous vectors and we follow their dynamics, not an equilibrium distribution.

## 6. Signal-propagation mean field (edge of chaos)

**Setting.** A deep random network at initialization, hᵢ^ℓ = Σⱼ Wᵢⱼ^ℓ φ(hⱼ^(ℓ−1)) + bᵢ^ℓ, with
Wᵢⱼ ~ N(0, σ_w²/N) and bᵢ ~ N(0, σ_b²).

**Derivation.** Each preactivation is a sum of N independent terms, so by the central limit theorem it is
Gaussian. Its variance and the correlation between two inputs obey one-dimensional maps:

$$q^{\ell} = \sigma_w^2\,\mathbb E_{z}\big[\varphi(\sqrt{q^{\ell-1}}\,z)^2\big] + \sigma_b^2, \qquad
c^{\ell} = \frac{\sigma_w^2\,\mathbb E\big[\varphi(u_1)\varphi(u_2)\big] + \sigma_b^2}{q^*},$$

with (u₁, u₂) Gaussian of variance q* and correlation c^(ℓ−1). The slope of the correlation map at c = 1,

$$\chi = \sigma_w^2\,\mathbb E_z\big[\varphi'(\sqrt{q^*}z)^2\big],$$

separates an ordered phase (χ < 1: all inputs flow to the same representation) from a chaotic one (χ > 1: nearby
inputs are pushed apart). χ = 1 is the [edge of chaos](DEFINITIONS.md#def-edge-of-chaos); for tanh with σ_b² = 0.05 it sits at σ_w² ≈ 1.774.

![Layer-to-layer correlation map: the RG-like flow with depth](../figures/layer_map_flow.png)

**Link to us.** It says nothing about training, so we use it only for the question "what would more layers do":
depth is an iterated map, like a renormalization-group flow, and initialization must sit near its critical point.

## 7. Bayesian mean field

### 7a. Infinite width: the network is a Gaussian process (NNGP)

**Setting.** f(x) = (1/√N) Σᵢ aᵢσ(wᵢ·x) with random aᵢ ~ N(0, 1) and wᵢ ~ N(0, I).

**Derivation.** f(x) is a sum of N independent, identically distributed terms, each of variance
𝔼_w[σ(w·x)²]/N. By the central limit theorem, for any finite set of inputs (f(x₁), …, f(x_P)) is jointly
Gaussian with covariance

$$K(x, x') = \mathbb E_{w}\big[\sigma(w\cdot x)\,\sigma(w\cdot x')\big].$$

For ReLU this is the arc-cosine [kernel](DEFINITIONS.md#def-tangent-kernel) K = (|x||x′|/2π)(sin θ + (π − θ)cos θ), θ the angle between x and x′. For
deep networks the same argument gives a recursion K^(ℓ+1) = σ_w² 𝔼[φ(u)φ(v)] + σ_b² over (u, v) ~ N(0, K^ℓ).

**Bayesian inference.** With prior p(θ) and Gaussian likelihood of noise variance σ², the posterior over functions
is a [Gaussian process](DEFINITIONS.md#def-nngp) with

$$\bar f(x) = K(x,X)\big(K(X,X) + \sigma^2 I\big)^{-1} y, \qquad
\operatorname{Var} f(x) = K(x,x) - K(x,X)\big(K(X,X)+\sigma^2 I\big)^{-1}K(X,x).$$

The kernel is the only [order parameter](DEFINITIONS.md#def-order-parameter), and it is fixed by the prior: no [feature learning](DEFINITIONS.md#def-rich-regime).

![Random networks become Gaussian as width grows; GP regression](../figures/mft_bayesian.png)

### 7b. Beyond the GP: kernel renormalization and adaptive kernels

Integrate out the readout weights a (Gaussian) first. What remains depends on the first layer only through the
empirical kernel Q(x, x′) = (1/N) Σᵢ σ(wᵢ·x)σ(wᵢ·x′):

$$Z = \int dQ\; \exp\Big(-N\,I(Q) \;-\; \chi\Big[\tfrac12\,y^{\top}(Q+\sigma^2 I)^{-1}y + \tfrac12\log\det(Q+\sigma^2 I)\Big]\Big),$$

where N·I(Q) is the large-deviation cost of an empirical kernel Q under the prior (minimized at Q = K, the NNGP
kernel) and χ measures how strongly the data pull on it (schematic; constants depend on conventions).

- **χ = O(1), N → ∞, data size P fixed:** the prior term wins, Q = K. This is the NNGP: [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory).
- **P ∝ N (Li, Sompolinsky 2021; Pacelli et al. 2023):** the data term is comparable; for deep linear networks the
  posterior kernel is the prior kernel multiplied by a scalar u fixed by a [self-consistent](DEFINITIONS.md#def-self-consistency) equation (kernel
  renormalization).
- **Mean-field output scaling (1/N instead of 1/√N), Seroussi, Naveh, Ringel 2023:** χ grows with N, the [saddle](DEFINITIONS.md#def-saddle)
  point moves Q toward the target's structure yyᵀ: the kernel adapts (feature learning at equilibrium).

**Link to us.** This is the equilibrium end point of noisy training in the scaling we use (section 10). Rubin,
Seroussi and Ringel (2024) used it to show that [grokking](DEFINITIONS.md#def-grokking) in a two-layer network is a first-order transition between
two saddle points, which is how we read our [grokking boundary](DEFINITIONS.md#def-grokking-boundary) γ_min(α).

## 8. NTK and lazy training

**Setting.** [NTK parameterization](DEFINITIONS.md#def-ntk-parameterization) f = (1/√N) Σᵢ aᵢσ(wᵢ·x), trained by gradient flow on squared loss.

**Derivation.** Linearize around the initial parameters θ₀: f(x; θ) ≈ f(x; θ₀) + ∇_θ f(x; θ₀)·(θ − θ₀). The
output then moves through the [tangent kernel](DEFINITIONS.md#def-tangent-kernel) K(x, x′) = ∇_θ f(x)·∇_θ f(x′). In this scaling each parameter
moves by O(1/√N), so dK/dt = O(1/√N) → 0: the kernel is frozen at K₀. Training is linear and solvable:

$$f_t(x) = f_0(x) + K_0(x,X)K_0^{-1}\big(I - e^{-\eta K_0 t/P}\big)\big(y - f_0(X)\big).$$

At t → ∞ this is [kernel regression](DEFINITIONS.md#def-kernel-regression) with K₀, which is not the [NNGP](DEFINITIONS.md#def-nngp) posterior mean: the NTK includes the
first-layer gradients, the NNGP kernel only the readout features. (Training only the readout gives the NNGP-type
kernel, which is why our [readout-only](DEFINITIONS.md#def-readout-only) [fine-tuning](DEFINITIONS.md#def-fine-tuning) is predicted by the [readout kernel](DEFINITIONS.md#def-readout-kernel).)

![NTK vs mean-field scaling: kernel and weight movement vs width](../figures/mft_ntk_vs_mup.png)

The figure trains the same network on the same task in both scalings for the same [function time](DEFINITIONS.md#def-function-time). In NTK scaling
(γ = 1/√N) the kernel change falls roughly like 1/N (0.15 at N = 64, 0.004 at N = 4096) and the weight change like 1/√N; in [mean-field scaling](DEFINITIONS.md#def-mup) (γ = 1) both
stay of order 1 at every [width](DEFINITIONS.md#def-width).

## 9. Two-layer mean field: the Wasserstein gradient flow (the theory we use)

**Setting.** f(x) = (1/(γN)) Σᵢ aᵢσ(wᵢ·x) = (1/γ)∫aσ(w·x) dρ(a, w), with ρ = (1/N)Σᵢ δ_θᵢ the empirical
[distribution of neurons](DEFINITIONS.md#def-neuron-distribution) θ = (a, w), trained by gradient flow with [learning rate](DEFINITIONS.md#def-learning-rate) ηγ²N.

**Equations.** Each [neuron](DEFINITIONS.md#def-neuron) moves in a [potential Ψ](DEFINITIONS.md#def-potential) that all neurons create together through the error:

$$\dot\theta_i = -\eta\gamma\,\nabla_\theta\Psi(\theta_i), \qquad \Psi(\theta) = \mathbb E_{x,y}\big[(f(x)-y)\,a\,\sigma(w\cdot x)\big],$$

and the cloud obeys the [continuity equation](DEFINITIONS.md#def-continuity-equation), a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of the loss:

$$\partial_t \rho = \eta\gamma\,\nabla_\theta\cdot\big(\rho\,\nabla_\theta\Psi\big) = \eta\gamma^2\,\nabla_\theta\cdot\Big(\rho\,\nabla_\theta\frac{\delta L}{\delta\rho}\Big).$$

**Why it is a [mean-field theory](DEFINITIONS.md#def-mean-field-theory).** Neuron i interacts with neuron j only through f, an average over all neurons.
As N → ∞, ρ becomes a smooth density and the equation becomes exact (Mei, Montanari, Nguyen 2018; Chizat, Bach 2018;
Rotskoff, Vanden-Eijnden 2018; Sirignano, Spiliopoulos 2018). Global convergence holds under conditions such as
full initial support and homogeneous [activations](DEFINITIONS.md#def-activation) (Chizat, Bach 2018).

**The dial γ.** In function space the γ's cancel (∂ₜf = −η𝔼[K(f − y)]), but each neuron moves at speed ηγ, so the
[kernel](DEFINITIONS.md#def-tangent-kernel) changes at a rate set by γ. γ = γ₀/√N gives the [NTK limit](DEFINITIONS.md#def-ntk-parameterization); fixed γ gives mean-field / [μP](DEFINITIONS.md#def-mup) scaling.
Full derivations: [Derivations](DERIVATIONS.md).

![Neurons moving in the potential they create together](../figures/mft_wgf.png)

The figure simulates the flow for a 2-D target made of two ReLU "teacher" neurons. Neurons start spread out;
the potential Ψ (colour, rescaled in each panel) pulls them; they condense on the two teacher directions
(φ = 0 and φ = 2.4) and Ψ flattens as the loss goes from 0.48 to 5 × 10⁻⁶.

| Symbol | Meaning |
| --- | --- |
| θ = (a, w) | one neuron: input weights w ∈ ℝ^D, readout a ∈ ℝ^C |
| ρ(a, w) | the distribution (density) of neurons |
| Ψ(θ) | the potential a neuron feels: how much moving it would change the loss |
| γ | [richness](DEFINITIONS.md#def-richness): output scale 1/γ, neuron speed ηγ |
| η | learning rate in [function time](DEFINITIONS.md#def-function-time) |
| N | [width](DEFINITIONS.md#def-width) = number of particles |

## 10. μP and Tensor Programs

Yang and Hu (2021) classified all "abc" parameterizations (layer multipliers N^(−a), initialization scale
N^(−b), [learning rate](DEFINITIONS.md#def-learning-rate) N^(−c)) and showed that only one family keeps every layer's features moving by Θ(1) as
N → ∞: the [maximal-update parameterization](DEFINITIONS.md#def-mup) μP. For a two-layer network:

| | NTK parameterization | μP / mean field |
| --- | --- | --- |
| Output | (1/√N) Σ aᵢσ(wᵢ·x) | (1/N) Σ aᵢσ(wᵢ·x) |
| In our notation | γ = γ₀/√N | γ = γ₀ fixed |
| Learning rate on θ | ηγ₀² (order 1) | ηγ₀²N (grows with N) |
| [Kernel](DEFINITIONS.md#def-tangent-kernel) change during training | O(1/√N) → 0 | O(1) |
| Limit | [NTK](DEFINITIONS.md#def-ntk-parameterization) / [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) | [Wasserstein flow](DEFINITIONS.md#def-wasserstein-gradient-flow) / [rich](DEFINITIONS.md#def-rich-regime) |

## 11. Dynamical mean-field theory (DMFT)

### 11a. In physics: one neuron in a self-consistent bath

**Setting** (Sompolinsky, Crisanti, Sommers 1988). A random recurrent network
ẋᵢ = −xᵢ + Σⱼ Jᵢⱼ φ(xⱼ), with Jᵢⱼ ~ N(0, g²/N).

**Derivation sketch.** Write the dynamics as a path integral (Martin–Siggia–Rose), average over the random
couplings J, and introduce the two-time correlation C(t, s) = (1/N)Σⱼ φ(xⱼ(t))φ(xⱼ(s)) as an [order parameter](DEFINITIONS.md#def-order-parameter).
The action becomes N times a function of C, so at large N a [saddle](DEFINITIONS.md#def-saddle) point fixes C, and the [neurons](DEFINITIONS.md#def-neuron) decouple. Each
neuron obeys the single-site equation

$$\dot x(t) = -x(t) + \eta(t), \qquad \langle \eta(t)\eta(s)\rangle = g^2\,C_\varphi(t,s) = g^2\,\langle \varphi(x(t))\,\varphi(x(s))\rangle .$$

The noise η is Gaussian, and its covariance is computed from the neuron's own output: that is the [self-consistency](DEFINITIONS.md#def-self-consistency).
At g < 1 activity decays to zero; at g > 1 the network is chaotic. (The same method, for quantum lattice models,
is the [DMFT](DEFINITIONS.md#def-dmft) of Georges and Kotliar.)

![DMFT of a random recurrent network, checked by simulation](../figures/mft_dmft.png)

Panel (c) checks the self-consistency directly in a simulation with N = 1000: the autocorrelation of the input each
neuron receives equals g² times the autocorrelation of the neurons' outputs.

### 11b. For training deep networks (Bordelon, Pehlevan 2022)

The same method applied to gradient-flow training of a deep network in [μP](DEFINITIONS.md#def-mup) scaling with a [richness](DEFINITIONS.md#def-richness) γ₀. The order
parameters are [kernels](DEFINITIONS.md#def-tangent-kernel) at pairs of times:

$$\Phi^{\ell}(x,x';t,s) = \frac1N\sum_i \varphi\big(h_i^{\ell}(x,t)\big)\varphi\big(h_i^{\ell}(x',s)\big), \qquad
G^{\ell}(x,x';t,s) = \frac1N\sum_i g_i^{\ell}(x,t)\,g_i^{\ell}(x',s),$$

(feature kernels and gradient kernels in each layer). Each neuron's preactivation is a single-site stochastic
process: a Gaussian field with covariance Φ^(ℓ−1), plus a γ₀-weighted memory term that integrates past errors and
gradients (schematically)

$$h^{\ell}(x,t) = u^{\ell}(x,t) + \gamma_0\int_0^t ds\,\sum_{x'}\big[\text{response} + \Phi^{\ell-1}(x,x';t,s)\,\Delta(x',s)\big]\,g^{\ell}(x',s),$$

with Δ = −∂L/∂f the error signal. The [NTK](DEFINITIONS.md#def-ntk-parameterization) is K(x, x′; t) = Σ_ℓ G^(ℓ+1)Φ^ℓ at equal times, and the output obeys
∂ₜf = Σ K Δ. γ₀ → 0 removes the memory term and gives the frozen NTK; γ₀ > 0 gives [feature learning](DEFINITIONS.md#def-rich-regime). The kernels
are found by sampling the single-site process and iterating to self-consistency.

**Link to us.** For a two-layer network with fixed input dimension, the "single site" is one neuron θ = (a, w):
its preactivation w·x is not a Gaussian field but a deterministic function of θ, and the only collective quantity
is the error Δ, i.e. f. DMFT then reduces to "one particle moving in Ψ", and the law of that particle is ρ_t: our
[Wasserstein flow](DEFINITIONS.md#def-wasserstein-gradient-flow). So we use the two-layer special case of DMFT, where it can be simulated exactly with N particles.

## 12. Mean-field Langevin: from our flow to Bayesian mean field

Add noise of temperature T to each [neuron](DEFINITIONS.md#def-neuron), dθᵢ = −ηγ(∇Ψ + λθᵢ)dt + √(2ηγT) dBᵢ. The cloud then obeys

$$\partial_t\rho = \eta\gamma\,\nabla\cdot\Big(\rho\,\nabla\big(\Psi + \tfrac{\lambda}{2}|\theta|^2\big)\Big) + \eta\gamma T\,\Delta\rho,$$

the [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of the free energy F[ρ] = γL[ρ] + (λ/2)∫|θ|²dρ + T∫ρ log ρ. Its stationary state is a
[self-consistent](DEFINITIONS.md#def-self-consistency) Gibbs distribution,

$$\rho^*(\theta) \propto \exp\Big(-\frac{\Psi^*(\theta) + \lambda|\theta|^2/2}{T}\Big),$$

which is exactly the Bayesian posterior of section 7b in [mean-field scaling](DEFINITIONS.md#def-mup) (Mei, Misiakiewicz, Montanari 2019;
Chizat 2022). Our runs are noiseless (T = 0, full-batch gradient descent), so they follow the flow, not the
equilibrium.

## 13. Replica and cavity methods (statistical mechanics of learning)

The older line (Gardner 1988; Engel and Van den Broeck 2001) treats the weights of a perceptron as a disordered
system with the training data as quenched disorder, in the limit where input dimension and data size grow together.
[Order parameters](DEFINITIONS.md#def-order-parameter) are overlaps R = w·w*/N with the teacher and Q = |w|²/N; the replica trick gives learning curves
such as ε_g = (1/π) arccos(R/√Q). It is the ancestor of the kernel-renormalization work above and of much
high-dimensional learning theory, but we do not use it.

## Sources

- [Mei, Montanari, Nguyen (2018), A mean field view of the landscape of two-layer neural networks](https://arxiv.org/abs/1804.06561)
- [Chizat, Bach (2018), Global convergence of gradient descent for over-parameterized models using optimal transport](https://arxiv.org/abs/1805.09545)
- [Rotskoff, Vanden-Eijnden (2018), Trainability and accuracy of neural networks: an interacting particle system approach](https://arxiv.org/abs/1805.00915)
- [Mei, Misiakiewicz, Montanari (2019), Mean-field theory of two-layers neural networks: dimension-free bounds and kernel limit](https://arxiv.org/abs/1902.06015)
- [Chizat, Oyallon, Bach (2019), On lazy training in differentiable programming](https://arxiv.org/abs/1812.07956)
- [Yang, Hu (2021), Tensor Programs IV: feature learning in infinite-width neural networks](https://arxiv.org/abs/2011.14522)
- [Bordelon, Pehlevan (2022), Self-consistent dynamical field theory of kernel evolution in wide neural networks](https://arxiv.org/abs/2205.09653)
- [Sompolinsky, Crisanti, Sommers (1988), Chaos in random neural networks, PRL 61, 259](https://doi.org/10.1103/PhysRevLett.61.259)
- [Li, Sompolinsky (2021), Statistical mechanics of deep linear neural networks: the back-propagating kernel renormalization](https://arxiv.org/abs/2012.04030)
- [Pacelli et al. (2023), A statistical mechanics framework for Bayesian deep neural networks beyond the infinite-width limit](https://arxiv.org/abs/2209.04882)
- [Seroussi, Naveh, Ringel (2023), Separation of scales and a thermodynamic description of feature learning in some CNNs](https://arxiv.org/abs/2112.15383)
- [Rubin, Seroussi, Ringel (2024), Grokking as a first order phase transition in two layer networks](https://arxiv.org/abs/2310.03789)
- Neal (1996), Bayesian Learning for Neural Networks; Lee et al. (2018), arXiv:1711.00165; Matthews et al. (2018), arXiv:1804.11271;
  Jacot, Gabriel, Hongler (2018), arXiv:1806.07572; Poole et al. (2016), arXiv:1606.05340; Schoenholz et al. (2017),
  arXiv:1611.01232; Jordan, Kinderlehrer, Otto (1998), SIAM J. Math. Anal. 29; Engel, Van den Broeck (2001),
  Statistical Mechanics of Learning (these from memory, not re-opened today).
