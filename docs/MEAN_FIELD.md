# Mean-field dictionary: what "mean-field theory" means in this project

**In one paragraph.** A wide two-layer network is a gas of N interacting particles (the hidden [neurons](DEFINITIONS.md#def-neuron)). Each
particle feels only the *average* effect of all the others, through the network's current error f − y; no
neuron talks to a particular other neuron. As N → ∞ the fluctuations around that average vanish like 1/√N, the
neurons become independent given the [mean field](DEFINITIONS.md#def-mean-field-theory), and training becomes a deterministic equation for the
distribution ρ of neurons. That is exactly the structure of the Curie–Weiss magnet or the Vlasov equation for a
plasma, and it is why "mean-field theory" is the right name.

## Comparison table

| Concept | Statistical mechanics (e.g. Curie–Weiss magnet, Vlasov gas) | This project (two-layer network) |
| --- | --- | --- |
| Degrees of freedom | spins sᵢ or particle positions | [neurons](DEFINITIONS.md#def-neuron) θᵢ = (aᵢ, wᵢ) ∈ ℝ^(D+C) |
| Number | N particles, [thermodynamic limit](DEFINITIONS.md#def-thermodynamic-limit) N → ∞ | [width](DEFINITIONS.md#def-width) N, mean-field limit N → ∞ (we use 512) |
| Interaction | all-to-all, strength 1/N (infinite range) | every neuron couples to every other through the shared output: U(θ, θ′) = 𝔼[φ(x;θ)φ(x;θ′)] |
| External field | magnetic field h | the data: V(θ) = −𝔼[y·φ(x;θ)] pulls each neuron toward the target |
| Energy (Hamiltonian) | H = −h Σ sᵢ − (J/2N) Σ sᵢsⱼ | the training loss as a functional of ρ: L[ρ] = ½𝔼y² + (1/γ)∫V dρ + (1/2γ²)∬U dρ dρ′, plus (λ/2γ)∫\|θ\|² dρ with [weight decay](DEFINITIONS.md#def-weight-decay) |
| [Mean field](DEFINITIONS.md#def-mean-field-theory) | the average magnetization m = ⟨s⟩ | the [potential Ψ](DEFINITIONS.md#def-potential)(θ) = 𝔼[(f − y)·φ(x;θ)], which depends on all neurons only through f |
| [Self-consistency](DEFINITIONS.md#def-self-consistency) | m = tanh(β(h + Jm)) | Ψ depends on f, f depends on ρ, ρ moves in Ψ; at noisy equilibrium ρ ∝ exp(−(Ψ + λ\|θ\|²/2)/T) |
| Temperature | T = 1/β | gradient noise (SGD / Langevin). Our runs are full-batch, so T = 0 |
| Control parameters | T, h, J | γ ([richness](DEFINITIONS.md#def-richness)), α (data), λ (weight decay), r ([domain distance](DEFINITIONS.md#def-domain-distance)) |
| Equation of motion | Glauber / Vlasov / McKean–Vlasov | θ̇ᵢ = −ηγ[∇Ψ(θᵢ) + λθᵢ]; for the cloud ∂ₜρ = ηγ∇·(ρ[∇Ψ + λθ]) |
| Dynamics type | Hamiltonian or overdamped | overdamped (gradient flow): energy only decreases, no momentum |
| [Order parameter](DEFINITIONS.md#def-order-parameter) | magnetization m | [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) (Part B); [disposition score](DEFINITIONS.md#def-disposition-score) m_k and [leakage](DEFINITIONS.md#def-leakage) (Part A) |
| Phases | paramagnet / ferromagnet | [memorizing](DEFINITIONS.md#def-memorization) ([kernel](DEFINITIONS.md#def-tangent-kernel)) / [generalizing](DEFINITIONS.md#def-generalization) (feature) |
| [Phase transition](DEFINITIONS.md#def-phase-transition) | ferromagnetic transition at T_c | [grokking boundary](DEFINITIONS.md#def-grokking-boundary) γ_min(α); first-order-like (Rubin, Seroussi, Ringel 2024) |
| Fluctuations | O(1/√N) around mean field | finite-width noise; our width check shows leakage flat from N = 256 to 2048 |
| Exactness | exact for infinite-range models | exact as N → ∞ (Mei–Montanari–Nguyen; Chizat–Bach) |

## The questions, one by one

**What is the Hamiltonian?** The training loss, viewed as an energy of interacting particles:

$$L[\rho]=\tfrac12\mathbb E[y^2]+\frac1\gamma\int V(\theta)\,d\rho+\frac1{2\gamma^2}\iint U(\theta,\theta')\,d\rho\,d\rho'+\frac{\lambda}{2\gamma}\int|\theta|^2d\rho,$$

with one-body [potential](DEFINITIONS.md#def-potential) V(θ) = −𝔼[yφ(x;θ)] (attraction to the target) and two-body interaction
U(θ, θ′) = 𝔼[φ(x;θ)φ(x;θ′)] (repulsion between [neurons](DEFINITIONS.md#def-neuron) that compute the same thing). Strictly it is an energy,
not a Hamiltonian: the dynamics are dissipative gradient flow, with no conjugate momentum. In the Bayesian
(equilibrium) view, exp(−L/T) is the Gibbs weight and L plays the role of H.

**How many dimensions is the theory in?**
- *Space:* none in the lattice sense. Every neuron interacts with every other (an all-to-all graph), the
  "infinite-dimensional" situation where [mean-field theory](DEFINITIONS.md#def-mean-field-theory) is exact.
- *Configuration space of one particle:* D + C dimensions: Part B 118 + 59 = 177; Part A 37 + 1 = 38.
  The field ρ(θ) lives on that space.
- *Time:* one dimension (training time τ). In field-theory language, [DMFT](DEFINITIONS.md#def-dmft) turns the network into a
  0 + 1-dimensional theory: a single "site" (one neuron) evolving in time, coupled to [self-consistent](DEFINITIONS.md#def-self-consistency) [kernels](DEFINITIONS.md#def-tangent-kernel).

**What is the equation of motion?** Three equivalent levels:

$$\dot\theta_i=-\eta\gamma\big[\nabla_\theta\Psi_t(\theta_i)+\lambda\theta_i\big],\qquad
\partial_t\rho_t=\eta\gamma\,\nabla_\theta\cdot\big(\rho_t[\nabla_\theta\Psi_t+\lambda\theta]\big),$$

$$\partial_tf_t(x)=-\eta\,\mathbb E\big[K_t(x,x')(f_t(x')-y')\big]-\eta\gamma\lambda k\,f_t(x),\qquad \partial_tK_t=O(\eta\gamma).$$

**What are the [fixed points](DEFINITIONS.md#def-fixed-point)?** A distribution ρ* is a fixed point when every neuron feels no force:
∇Ψ*(θ) + λθ = 0 wherever ρ* has mass.
- Without [weight decay](DEFINITIONS.md#def-weight-decay), *every network that fits the training set exactly* has Ψ ≡ 0, so it is a fixed point.
  [Memorizing](DEFINITIONS.md#def-memorization) and [generalizing](DEFINITIONS.md#def-generalization) solutions are both fixed points: a huge degenerate manifold. Which one training
  reaches is decided by the dynamics (the implicit bias of the flow), not by the energy.
- With weight decay the degeneracy is lifted: fixed points minimize L + λ-term, and low-norm solutions
  (the Fourier solution has lower norm than memorization) win.
- In the reduced picture: **O** (start), **M** (memorizing kernel solution) and **G** (Fourier solution).
  Above the boundary γ_min(α), M is a *[saddle](DEFINITIONS.md#def-saddle)*: attracting in the fast "fit the data" directions, weakly
  repelling along the slow "learn features" direction, so the network lingers there (the [grokking](DEFINITIONS.md#def-grokking) delay) and
  then escapes to G. Below the boundary, M is effectively *stable*: no grokking.

**What is the RG flow here?** Honest answer: a two-layer network has no renormalization-group flow in the strict
sense. Three things play RG-like roles:
1. *[Width](DEFINITIONS.md#def-width) as system size:* N → ∞ is the mean-field fixed point; 1/N corrections are irrelevant there.
2. *γ as a coupling:* at γ = 0 the dynamics are linear (a "free", Gaussian-process theory: [kernel regression](DEFINITIONS.md#def-kernel-regression));
   γ switches on the nonlinear feedback between features and errors. Grokking time scales like γ^(−ν) with ν
   growing toward the boundary (1.46 at α = 0.7 up to 2.76 at α = 0.45), the kind of scaling seen near critical points.
3. *Depth:* in deeper networks the kernel is passed from layer to layer by a map c_{ℓ+1} = F(c_ℓ). Iterating it
   is a genuine discrete flow with fixed points; its stability separates ordered and chaotic phases, with the
   "[edge of chaos](DEFINITIONS.md#def-edge-of-chaos)" as the critical point. (Roberts, Yaida and Hanin develop this RG analogy in detail.)

## Diagrams

![Phase portrait](../figures/phase_portrait.png)

**Phase portrait from real runs.** x-axis: [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) (0.03 = random features, 0.5 = pure Fourier features).
y-axis: test accuracy (0.017 = chance, 1 = perfect [generalization](DEFINITIONS.md#def-generalization)). Each curve is one run; arrows show the
direction of training. All runs start at O (memorized, random features). Every run that [groks](DEFINITIONS.md#def-grokking) follows the *same
curve* to G, whatever γ and α: test accuracy is a single function of the [order parameter](DEFINITIONS.md#def-order-parameter). Runs below the boundary
(α = 0.4 with γ = 1 or 3; α = 0.5 with γ = 0.5) stall near O. What γ changes is the *speed* along the curve,
not the curve.

![Schematic flow](../figures/schematic_flow.png)

**Schematic flow diagram (a caricature, not fitted).** Two collective coordinates: m = how much the network
relies on [memorization](DEFINITIONS.md#def-memorization), g = how much on generalizing features; the remaining training error is 1 − m − g. Model:
ṁ = 3(1 − m − g) − 0.5mg (the [kernel](DEFINITIONS.md#def-tangent-kernel) fits fast), ġ = 2εg(1 − g) (features grow slowly; ε > 0 above the boundary,
ε < 0 below). Left: M is a [saddle](DEFINITIONS.md#def-saddle) and G is stable; trajectories reach M quickly, crawl along the line m + g = 1,
then end at G (grokking). Right: M is stable; G is never reached. Crossing the boundary γ_min(α) flips the sign of
ε: a bifurcation in which M changes from a saddle to a stable node.

![Layer map](../figures/layer_map_flow.png)

**The RG-like flow of deep networks (not our two-layer model).** For a deep tanh network, two inputs with
correlation c_ℓ at layer ℓ have correlation c_{ℓ+1} = F(c_ℓ) at the next. Left: the map F; [fixed points](DEFINITIONS.md#def-fixed-point) are where
it crosses the diagonal. Right: iterating from c₀ = 0.2. Ordered phase (σ_w² = 1): all inputs flow to c = 1 (the
network forgets their differences). Chaotic phase (σ_w² = 3): c = 1 is unstable and inputs settle at a fixed point c* ≈ 0.26, decorrelated.
At the [edge of chaos](DEFINITIONS.md#def-edge-of-chaos) (σ_w² ≈ 1.77 for σ_b² = 0.05, where the map's slope at c = 1 equals 1) the approach is slowest,
so information about inputs survives through many layers: the regime in which deep networks train well.
This is what more layers would add to our picture.
