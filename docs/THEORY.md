# Theory: mean-field networks with an explicit richness γ

The theory behind the project, built up step by step (from the living doc's "Tutorial & Q&A" tab, sections 1–3b).
Full step-by-step derivations: [Derivations](DERIVATIONS.md). Other mean-field theories: [Mean-field theories compared](MF_THEORIES.md).

## 1. Which mean-field theory, and why

**Short answer.** The two-layer "particle" [mean field](DEFINITIONS.md#def-mean-field-theory) in [μP](DEFINITIONS.md#def-mup) scaling, with one [richness](DEFINITIONS.md#def-richness) dial γ.

**What "mean field" means here.** In physics, mean-field theory replaces many interacting particles by one
particle moving in the average field of all the others. It is exact when the number of particles N → ∞ and
each particle's influence is of order 1/N. A wide network has exactly this structure: each hidden [neuron](DEFINITIONS.md#def-neuron) is a
particle and the output is an average over neurons,

$$f(x)=\frac{1}{\gamma N}\sum_{i=1}^{N}a_i\,\sigma(w_i\cdot x).$$

**Theories that share the name.**

| Framework | What it describes | Role here |
| --- | --- | --- |
| [Signal propagation](DEFINITIONS.md#def-signal-propagation) ([edge of chaos](DEFINITIONS.md#def-edge-of-chaos)) | Untrained random networks; correlations through depth | Skip: nothing about training |
| [Lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) / [NTK limit](DEFINITIONS.md#def-ntk-parameterization) (Jacot et al. 2018; Chizat, Oyallon, Bach 2019) | Output ∝ 1/√N; neurons barely move; fixed-kernel method | [Baseline](DEFINITIONS.md#def-baseline): closed-form predictions |
| Two-layer mean field (Mei, Montanari, Nguyen 2018; Chizat, Bach 2018) | Output ∝ 1/N; neurons move O(1); PDE for the [neuron distribution](DEFINITIONS.md#def-neuron-distribution) | **Main framework** |
| μP / Tensor Programs (Yang, Hu 2021) | Feature-learning scalings at any depth | Recipe for scaling init, output, [learning rate](DEFINITIONS.md#def-learning-rate) |
| [DMFT](DEFINITIONS.md#def-dmft) (Bordelon, Pehlevan) | Exact infinite-width dynamics via two-time [kernels](DEFINITIONS.md#def-tangent-kernel) | Reading only (too heavy for one week) |
| Adaptive-kernel / Bayesian equilibrium (Seroussi, Naveh, Ringel 2023; Rubin, Seroussi, Ringel 2024) | Long noisy training as an equilibrium ensemble; free energy | Interpretation of [grokking](DEFINITIONS.md#def-grokking) as a first-order transition |

**Why this choice.** (1) One object, the neuron cloud ρ(a, w), describes both parts. (2) A finite network
trained this way is an N-particle simulation of the limiting PDE. (3) γ is the dial used by the anchor papers
(Kumar et al. 2024 on grokking; Lauditi, Bordelon, Pehlevan 2026 on [fine-tuning](DEFINITIONS.md#def-fine-tuning)). (4) Both ends have formulas.

**What learning a feature looks like.** Fit y = tanh(u·x) with a wide ReLU network. Lazy (small γ): the w_i stay
at random directions and the network reweights random features. [Rich](DEFINITIONS.md#def-rich-regime) (γ ~ 1): the particles w_i drift toward ±u
and pile up there; the learned feature is a peak of ρ at u.

## 2. Wasserstein gradient flow

Gradient descent on the space of probability distributions, with distance given by optimal transport.

**Distance.**
$$W_2(\mu,\nu)^2=\inf_{\pi\in\Pi(\mu,\nu)}\int|x-y|^2\,d\pi(x,y)
=\inf\int_0^1\int|v_t|^2\,d\rho_t\,dt\ \ \text{s.t.}\ \ \partial_t\rho_t+\nabla\cdot(\rho_tv_t)=0 .$$

**Geometry (Otto calculus).** Tangent vectors at ρ are velocity fields v; the inner product is
⟨v₁, v₂⟩_ρ = ∫ v₁·v₂ dρ.

**Steepest descent.** For a functional F[ρ],
$$\frac{dF}{dt}=\int\frac{\delta F}{\delta\rho}\,\partial_t\rho=\int\nabla\frac{\delta F}{\delta\rho}\cdot v\,d\rho
\quad\Rightarrow\quad v=-\nabla\frac{\delta F}{\delta\rho},\qquad
\partial_t\rho=\nabla\cdot\Big(\rho\,\nabla\frac{\delta F}{\delta\rho}\Big).$$

**Classic examples (Jordan–Kinderlehrer–Otto 1998).** Entropy ∫ρ log ρ → heat equation;
∫V dρ + T∫ρ log ρ → Fokker–Planck; ½∬W(x−y) dρ dρ → McKean–Vlasov. [JKO step](DEFINITIONS.md#def-jko-step):
ρ_{k+1} = argmin_ρ [F[ρ] + W₂²(ρ, ρ_k)/(2τ)].

**Neural networks.** With φ(x; θ) = aσ(w·x) and f_ρ = ∫φ dρ, the squared loss is an interacting-particle energy
$$L[\rho]=\text{const}+\int V\,d\rho+\tfrac12\iint U\,d\rho\,d\rho',\quad
V(\theta)=-\mathbb E[y\,\varphi(x;\theta)],\quad U(\theta,\theta')=\mathbb E[\varphi(x;\theta)\varphi(x;\theta')].$$
V pulls [neurons](DEFINITIONS.md#def-neuron) toward the target; U pushes apart neurons computing the same thing. Gradient descent on each
neuron is θ̇_i = −∇Ψ(θ_i) with Ψ = δL/δρ; as N → ∞ the empirical measure solves ∂_tρ = ∇·(ρ∇Ψ).
L is convex in ρ (global-convergence results); Langevin noise adds T∫ρ log ρ and gives a [self-consistent](DEFINITIONS.md#def-self-consistency) Gibbs
stationary state — the bridge to the free-energy picture of [grokking](DEFINITIONS.md#def-grokking).

## 3. The network as a particle system (code ↔ equations)

```python
H = X @ W.T                          # h_i(x) = w_i . x
S = sigma(H)
F = S @ A / (gamma * N)              # f(x) = 1/(gamma N) sum_i a_i sigma(w_i . x)
R = (F - Y) / P                      # l'(f, y), averaged over data
gA = S.T @ R                         # grad_a Psi(theta_i)
gW = ((R @ A.T) * dsigma(H)).T @ X   # grad_w Psi(theta_i)
A -= eta * gamma * (gA + wd * A)     # theta_i' = -eta gamma (grad Psi + lambda theta)
W -= eta * gamma * (gW + wd * W)
```

Implementation choices: [symmetric initialization](DEFINITIONS.md#def-symmetric-initialization) (pairs (w, a), (w, −a), so f₀ = 0); time measured as
τ = Σ_t η_t; closed-form [kernel](DEFINITIONS.md#def-tangent-kernel)


$$K(x,x')=\frac1N\sum_i\Big[\sigma(w_i\cdot x)\,\sigma(w_i\cdot x')\,I_C+a_ia_i^{\top}\,\sigma'(w_i\cdot x)\,\sigma'(w_i\cdot x')\,(x\cdot x')\Big]$$


## 3b. Equation review with γ explicit

**Notation.** One [neuron](DEFINITIONS.md#def-neuron) is θ = (a, w) with readout a ∈ ℝ^C and input weights w ∈ ℝ^D; its contribution to the
output is φ(x; θ) = aσ(w·x). [Width](DEFINITIONS.md#def-width) N, [richness](DEFINITIONS.md#def-richness) γ, [learning rate](DEFINITIONS.md#def-learning-rate) η, [weight decay](DEFINITIONS.md#def-weight-decay) λ, noise temperature T;
𝔼 is the average over the training data. Initialization: a ~ N(0, 1), w ~ N(0, σ_w²I), the same for every N and γ.

**1. Network.** The output is an average over the [cloud of neurons](DEFINITIONS.md#def-neuron-distribution) ρ_N:

$$
f(x)=\frac{1}{\gamma N}\sum_{i=1}^{N}\varphi(x;\theta_i)=\frac{1}{\gamma}\int\varphi(x;\theta)\,d\rho_N(\theta),
\qquad \rho_N=\frac{1}{N}\sum_{i=1}^{N}\delta_{\theta_i}
$$

**2. Loss.** Half the mean squared error:

$$
L=\tfrac12\,\mathbb{E}\,\big|f(x)-y\big|^2
$$

**3. Update (what the code does).** The learning rate ηγ²N is the mean-field ([μP](DEFINITIONS.md#def-mup)) choice:

$$
\theta_i\;\leftarrow\;\theta_i-\eta\gamma^2N\,\nabla_{\theta_i}L-\eta\gamma\lambda\,\theta_i
$$

**4. Particle velocity.** Every neuron moves in the same [potential Ψ](DEFINITIONS.md#def-potential), made by all neurons through the error f − y:

$$
\dot\theta_i=-\eta\gamma\,\big[\nabla_\theta\Psi_t(\theta_i)+\lambda\,\theta_i\big],
\qquad
\Psi_t(\theta)=\mathbb{E}\big[(f_t(x)-y)\cdot\varphi(x;\theta)\big]
$$

**5. [Mean-field PDE](DEFINITIONS.md#def-continuity-equation).** The cloud flows like a fluid (a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow)); the last term appears only with
Langevin noise:

$$
\partial_t\rho_t=\eta\gamma\,\nabla_\theta\cdot\Big(\rho_t\,\big[\nabla_\theta\Psi_t+\lambda\theta\big]\Big)+\eta\gamma T\,\Delta_\theta\rho_t
$$

**6. [Tangent kernel](DEFINITIONS.md#def-tangent-kernel).** How strongly training on x′ moves the output at x. It does not contain γ at fixed ρ:

$$
K_t(x,x')=\int\nabla_\theta\varphi(x;\theta)\cdot\nabla_\theta\varphi(x';\theta)\,d\rho_t(\theta)
$$

**7. Output dynamics.** The learning term has no γ; weight decay adds a pull toward 0 (k = 2 for ReLU, 3 for σ = h²):

$$
\partial_t f_t(x)=-\eta\,\mathbb{E}_{x',y'}\big[K_t(x,x')\,(f_t(x')-y')\big]-k\,\eta\gamma\lambda\,f_t(x)
$$

**8. Kernel dynamics.** The kernel moves at a speed proportional to γ:

$$
\partial_t K_t(x,x')=-\eta\gamma\int\nabla_\theta\big[\nabla_\theta\varphi(x;\theta)\cdot\nabla_\theta\varphi(x';\theta)\big]\cdot\big[\nabla_\theta\Psi_t+\lambda\theta\big]\,d\rho_t=O(\eta\gamma)
$$

**9. Meaning of γ.** For bounded gradients, the particle and output equations give these characteristic rates. Their coefficients depend on the current weights and residuals.

$$
\dot\theta_i=O(\eta\gamma),\qquad \partial_t f_{\rm data}=O(\eta)
$$

**10. [Lazy limit](DEFINITIONS.md#def-lazy-regime-lazy-theory) γ → 0.** The kernel is frozen and training is [kernel regression](DEFINITIONS.md#def-kernel-regression):

$$
f_t(x)=f_0(x)+K(x,X)\,K(X,X)^{-1}\Big(I-e^{-\eta K(X,X)\,t/n}\Big)\big(y-f_0(X)\big)
$$

**11. Parameterizations.** γ = 1/√N is the [NTK parameterization](DEFINITIONS.md#def-ntk-parameterization) (output ∝ 1/√N, [frozen kernel](DEFINITIONS.md#def-frozen-kernel) as N → ∞);
γ fixed as N → ∞ is mean-field / μP.

**12. Noisy equilibrium.** With temperature T the cloud settles into a [self-consistent](DEFINITIONS.md#def-self-consistency) Gibbs distribution:

$$
\rho_\infty(\theta)\;\propto\;\exp\Big(-\frac{\Psi_\infty(\theta)+\tfrac{\lambda}{2}|\theta|^2}{T}\Big)
$$

**13. Time.** [Function time](DEFINITIONS.md#def-function-time) is τ = Σ_t η_t. [Grokking](DEFINITIONS.md#def-grokking) runs start at η = 0.4/γ for γ > 1.

**14. Part B.** σ(h) = h², C = p outputs, x = [e_a; e_b]. The [order parameter](DEFINITIONS.md#def-order-parameter) is the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) of each neuron's
weights, with P_ν = |ŵ(ν)|² the power at frequency ν:

$$
\mathrm{IPR}=\frac{\sum_\nu P_\nu^2}{\big(\sum_\nu P_\nu\big)^2}
$$

**15. Part A.** σ = ReLU, C = 1; [disposition score](DEFINITIONS.md#def-disposition-score), [leakage](DEFINITIONS.md#def-leakage) and [lazy prediction](DEFINITIONS.md#def-kernel-prediction) in [Experiments](EXPERIMENTS.md).

**[Kernel speed](DEFINITIONS.md#def-kernel-speed).** Measured on a fixed probe set as

$$
v_K(\tau)=\frac{\|K_{\tau+\Delta}-K_\tau\|_F}{\|K_\tau\|_F\,\Delta}
$$


(logged as `vK` by `scripts/run_grokking_long.py`). Each neuron moves at speed ηγ, so v_K is at most O(γ). With the
[symmetric initialization](DEFINITIONS.md#def-symmetric-initialization) used here, neurons come in pairs (w, a), (w, −a): their w-gradients are opposite and their
a-gradients equal, so the first-order change of K cancels within each pair. The early kernel change is therefore
O(γ²) — measured slope 1.91 over 51 grokking runs (`figures/B_kernel_speed.png`).

**NTK parameterization (Jacot et al. 2018).** $f=\frac{1}{\sqrt N}\sum_ia_i\sigma(w_i\cdot x/\sqrt D)$ with O(1) learning
rate: at initialization f is a [Gaussian process](DEFINITIONS.md#def-nngp); during training each weight moves O(1/√N) and the kernel stays
fixed. In our notation this is γ = 1/√N.
