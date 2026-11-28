# Derivations, step by step

**What this page does.** It derives every equation the project relies on, from the network definition to the
[spillover](DEFINITIONS.md#def-spillover) formula of Part A and the Fourier solution of Part B, with γ explicit and with the line of code each
step corresponds to. Notation: training set of P points, 𝔼 = average over it, loss L = ½𝔼[(f(x) − y)²]
(the code's `0.5 * sum((F - Y)**2) / P`).

## D1. The network is an average over a cloud of neurons

$$f(x) = \frac{1}{\gamma N}\sum_{i=1}^{N} a_i\,\sigma(w_i\cdot x) = \frac{1}{\gamma}\int a\,\sigma(w\cdot x)\,d\rho(a,w),
\qquad \rho = \frac1N\sum_{i=1}^N \delta_{(a_i,w_i)} .$$

Write φ(θ; x) = aσ(w·x) for one [neuron](DEFINITIONS.md#def-neuron)'s contribution, θ = (a, w). The second form is just the definition of an
average over the empirical distribution ρ. Nothing is approximated yet. Code: `S @ A / (gamma * N)`.

## D2. Gradient descent moves each neuron in a potential Ψ

Differentiate the loss with respect to one [neuron](DEFINITIONS.md#def-neuron):

$$\frac{\partial L}{\partial a_i} = \frac{1}{\gamma N}\,\mathbb E\big[(f-y)\,\sigma(w_i\cdot x)\big], \qquad
\frac{\partial L}{\partial w_i} = \frac{1}{\gamma N}\,\mathbb E\big[(f-y)\,a_i\,\sigma'(w_i\cdot x)\,x\big].$$

Both are (1/(γN)) times the gradient of one function evaluated at θᵢ:

$$\Psi(\theta) = \mathbb E\big[(f(x)-y)\,a\,\sigma(w\cdot x)\big], \qquad \frac{\partial L}{\partial\theta_i} = \frac{1}{\gamma N}\nabla_\theta\Psi(\theta_i).$$

Choose the [learning rate](DEFINITIONS.md#def-learning-rate) ηγ²N (the mean-field / [μP](DEFINITIONS.md#def-mup) choice). Gradient flow becomes

$$\dot\theta_i = -\eta\gamma^2 N\,\frac{\partial L}{\partial\theta_i} = -\eta\gamma\,\nabla_\theta\Psi(\theta_i).$$

Every neuron obeys the same equation; neurons differ only in where they sit. They interact only through f inside Ψ.
Code: `R = (F - Y)/P; gA = S.T @ R; gW = ((R @ A.T) * dsigma(H)).T @ X; A -= eta*gamma*gA`.

## D3. The cloud obeys a continuity equation

Take any smooth test function g(θ) and follow its average over the cloud:

$$\frac{d}{dt}\int g\,d\rho_t = \frac1N\sum_i \nabla g(\theta_i)\cdot\dot\theta_i = -\eta\gamma\int \nabla g\cdot\nabla\Psi\;d\rho_t
= \eta\gamma\int g\;\nabla\cdot(\rho_t\nabla\Psi)\,d\theta,$$

the last step by integration by parts. Since this holds for every g,

$$\partial_t\rho_t = \eta\gamma\,\nabla_\theta\cdot\big(\rho_t\,\nabla_\theta\Psi_t\big).$$

The empirical measure has total mass one. Each neuron contributes mass 1/N and moves with velocity v = −ηγ∇Ψ. The continuity equation holds weakly for the empirical measure. Under appropriate convergence and regularity assumptions it also describes the limiting distribution.

## D4. It is a gradient flow in Wasserstein space

View the loss as a functional of ρ, L[ρ] = ½𝔼[(f_ρ(x) − y)²] with f_ρ = (1/γ)∫φ dρ. Its first variation is

$$\frac{\delta L}{\delta\rho}(\theta) = \mathbb E\Big[(f_\rho - y)\,\frac{\delta f_\rho}{\delta\rho}(\theta)\Big] = \frac1\gamma\,\mathbb E\big[(f-y)\,\varphi(\theta;x)\big] = \frac{\Psi(\theta)}{\gamma}.$$

So D3 reads ∂ₜρ = ηγ²∇·(ρ∇ δL/δρ): mass flows downhill along the gradient of δL/δρ. That is the definition of a
[Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow). Two consequences:

$$\frac{dL}{dt} = \int\frac{\delta L}{\delta\rho}\,\partial_t\rho = -\eta\gamma^2\int\Big|\nabla\frac{\delta L}{\delta\rho}\Big|^2 d\rho \;\le\; 0,$$

so the loss never increases; and a small time step h of the flow is the [JKO step](DEFINITIONS.md#def-jko-step)
ρ_(k+1) = argmin_ρ { L[ρ] + W₂²(ρ, ρ_k)/(2ηγ²h) }: decrease the loss while paying, in squared transport distance
W₂², for every bit of mass moved. "Wasserstein" refers to that distance: the cheapest total squared distance to move
one [cloud of neurons](DEFINITIONS.md#def-neuron-distribution) onto another.

## D5. In function space the γ's cancel

Follow the output at a fixed input x with the chain rule:

$$\partial_t f(x) = \frac{1}{\gamma N}\sum_i \nabla_\theta\varphi(\theta_i;x)\cdot\dot\theta_i
= -\frac{\eta\gamma}{\gamma N}\sum_i \nabla\varphi(\theta_i;x)\cdot\mathbb E_{x'}\big[(f(x')-y')\nabla\varphi(\theta_i;x')\big].$$

The γ in the speed cancels the 1/γ in the output:

$$\boxed{\;\partial_t f(x) = -\eta\,\mathbb E_{x'}\big[K(x,x')\,(f(x')-y')\big],\qquad K(x,x') = \frac1N\sum_i\nabla_\theta\varphi(\theta_i;x)\cdot\nabla_\theta\varphi(\theta_i;x').\;}$$

For φ = aσ(w·x) the [kernel](DEFINITIONS.md#def-tangent-kernel) has a readout part and a first-layer part:

$$K(x,x') = \frac1N\sum_i\Big[\sigma(w_i\cdot x)\sigma(w_i\cdot x') + a_i^2\,\sigma'(w_i\cdot x)\sigma'(w_i\cdot x')\,(x\cdot x')\Big].$$

Code: `K = (S1 @ S2.T + ((D1 * a2) @ D2.T) * (X1 @ X2.T)) / N`. So at a given cloud ρ, the output always moves at the
same speed whatever γ is; γ only sets how fast the cloud, and so K, moves (D6).

**With [weight decay](DEFINITIONS.md#def-weight-decay) λ** (θ̇ = −ηγ(∇Ψ + λθ)) there is one more term. For ReLU, φ is 2-homogeneous in θ
(θ·∇φ = 2φ); for the quadratic [activation](DEFINITIONS.md#def-activation) of Part B it is 3-homogeneous. With degree k,

$$\partial_t f(x) = -\eta\,\mathbb E\big[K(f-y)\big] - k\,\eta\gamma\lambda\,f(x),$$

a uniform pull of the output toward 0 whose strength grows with γ: weight decay is not γ-neutral.

## D6. The kernel moves at a speed set by γ (and ∝ γ² at the start)

K is an average of a smooth function of each [neuron](DEFINITIONS.md#def-neuron), k(θ; x, x′) = ∇φ(θ;x)·∇φ(θ;x′), so

$$\partial_t K = \frac1N\sum_i\nabla_\theta k(\theta_i)\cdot\dot\theta_i = O(\eta\gamma).$$

The output data term is O(η). The factor γ sets the scale for feature motion, and the measured [kernel speed](DEFINITIONS.md#def-kernel-speed) also depends on the weights, data, and residuals.

For the smooth quadratic network with λ = 0, the first-order term vanishes at our symmetric initialization. Neurons come in pairs
θ⁺ = (a, w), θ⁻ = (−a, w), so f₀ = 0 and Ψ₀(θ) = −𝔼[y aσ(w·x)]. Under a → −a:

| Quantity | Parity in a |
| --- | --- |
| k(θ) = σ(w·x)σ(w·x′) + a²σ′(w·x)σ′(w·x′)(x·x′) | even |
| ∂ₐk = 2aσ′σ′(x·x′) | odd |
| ∇_w k | even |
| θ̇ₐ = ηγ𝔼[yσ(w·x)] | even |
| θ̇_w = ηγ a𝔼[yσ′(w·x)x] | odd |

Each product ∂ₐk·θ̇ₐ and ∇_w k·θ̇_w is odd, so the two members of a pair cancel: ∂ₜK = 0 at t = 0. The first
surviving term is second order in the displacement, so early in training

$$K(t) - K(0) \;\approx\; c\,(\eta\gamma t)^2 = c\,\gamma^2\tau^2, \qquad \tau = \eta t \;\text{(function time)}.$$

We measured the early kernel velocity across γ and found a slope of 1.91 on a log–log plot (`figures/B_kernel_speed.png`),
matching this γ² law rather than the naive γ.

## D7. Lazy limit: the frozen-kernel solution

If γ → 0 the [kernel](DEFINITIONS.md#def-tangent-kernel) stays at K = K(0). On the training set, write the residual r(t) = f(X) − y (a P-vector) and
K_XX = K(X, X). D5 becomes linear:

$$\dot r = -\frac{\eta}{P}K_{XX}\,r \quad\Rightarrow\quad r(t) = e^{-\eta K_{XX}t/P}\,r(0).$$

At any other input x, ∂ₜf(x) = −(η/P)K(x,X) r(t). Integrate from 0 to t:

$$\Delta f_t(x) = -\frac{\eta}{P}K(x,X)\int_0^t e^{-\eta K_{XX}s/P}ds\;r(0)
= K(x,X)\,K_{XX}^{-1}\big(I - e^{-\eta K_{XX}t/P}\big)\big(y - f_0(X)\big).$$

This is the formula behind every "[kernel prediction](DEFINITIONS.md#def-kernel-prediction)" in Part A (`metrics.lazy_finetune_prediction`). At t → ∞ it is
[kernel regression](DEFINITIONS.md#def-kernel-regression) of the error onto x.

## D8. Spillover = kernel overlap along the feature being changed

Apply D7 to Part A. Inputs x = [r·e_k, z, 1]; pretraining makes f₀ ≈ t_k·z + h(z) on every [domain](DEFINITIONS.md#def-domain), with the
[disposition](DEFINITIONS.md#def-disposition) feature h(z) = tanh(2u·z). [Fine-tuning](DEFINITIONS.md#def-fine-tuning) uses domain 1 with the disposition flipped, y = t₁·z − h(z), so the
error to be fitted is

$$y - f_0(X_1) \approx -2\,h(Z_1).$$

The change on another domain k is

$$\Delta f(x_k) = -2\,K(x_k,X_1)\,K_{11}^{-1}\big(I - e^{-\eta K_{11}t/P}\big)\,h(Z_1).$$

The [disposition score](DEFINITIONS.md#def-disposition-score) is the projection on h, m_k = ⟨f − t_k·z, h⟩_k / ⟨h, h⟩_k, so the fine-tuned domain moves by
Δm₁ ≈ −2 and domain k by a fraction of that. If h(Z₁) is close to an eigenvector of K₁₁ (eigenvalue λ_h), the
inverse acts as 1/λ_h and

$$\text{leakage}_k = \frac{\Delta m_k}{\Delta m_1} \approx \frac{h(Z_k)^{\top}K(X_k,X_1)\,h(Z_1)}{h(Z_1')^{\top}K(X_1',X_1)\,h(Z_1)} \equiv \kappa_h(r).$$

So the [spillover](DEFINITIONS.md#def-spillover) is the **[kernel overlap](DEFINITIONS.md#def-kernel-overlap) between the two domains, measured along the feature being changed**.
Where r enters: x·x′ = z·z′ + 1 + r²δ_kk′, so the first-layer part of K loses the r² term across domains, and the
ReLU gates σ′(w·x) differ between domains when w has weight on the domain coordinates. Both reduce κ_h as r grows.

The [kernel](DEFINITIONS.md#def-tangent-kernel) itself, for 280 inputs sorted by domain: at r = 0 within-domain and cross-domain entries are alike; at r = 6 only the diagonal blocks survive.

![The kernel between the four domains](../figures/kernel_blocks.png)

![Kernel overlap vs measured lazy leakage](../figures/deriv_kernel_overlap.png)

The plain average overlap (grey) falls fast with r because it is dominated by the r² and constant parts of the
[kernel](DEFINITIONS.md#def-tangent-kernel), which carry no information about z. The overlap along h (orange) tracks the measured [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) [leakage](DEFINITIONS.md#def-leakage) (blue):
1.02 vs 1.04 at r = 0, 0.80 vs 0.89 at r = 2, 0.51 vs 0.60 at r = 6. The remaining gap is the eigenvector
approximation; the full formula D7 matches the measurement to within 1% (ratio 1.00 ± 0.01 at γ = 0.01).

## D9. Readout-only fine-tuning is exactly linear at any γ

Freeze w and train only a. Then f(x) = (1/(γN))Σᵢ aᵢσ(wᵢ·x) is linear in the trained parameters, and D5 holds
with the readout part of the [kernel](DEFINITIONS.md#def-tangent-kernel) only,

$$K_a(x,x') = \frac1N\sum_i\sigma(w_i\cdot x)\,\sigma(w_i\cdot x'),$$

which stays constant because w is frozen. With zero weight decay, D7 is exact in continuous time at every γ. For s Euler steps, replace the exponential in D7 with $(I-\eta K_a/n)^s$. This is why [readout-only](DEFINITIONS.md#def-readout-only)
[fine-tuning](DEFINITIONS.md#def-fine-tuning) closely matched the continuous-time [kernel prediction](DEFINITIONS.md#def-kernel-prediction) in the archived runs. The readout features σ(w·x) of the pretrained net are
shared by all [domains](DEFINITIONS.md#def-domain), so K_a's overlap along h is close to 1, and every domain flips ([leakage](DEFINITIONS.md#def-leakage) ≈ 1): the LLM-like
broad misalignment. K_a is the conjugate (NNGP-type) kernel of section 7 in the theories page.

## D10. NTK scaling vs mean-field scaling

Put γ = γ₀/√N. Then f = (1/(γ₀√N))Σ aσ(w·x) is the [NTK parameterization](DEFINITIONS.md#def-ntk-parameterization) and each [neuron](DEFINITIONS.md#def-neuron) moves at speed
ηγ₀/√N. Over a fixed [function time](DEFINITIONS.md#def-function-time) τ the displacement is |Δθ| = O(τγ₀/√N) → 0, and K changes by O(1/√N) at first
order (O(1/N) when the pair cancellation of D6 applies). With γ = γ₀ fixed, |Δθ| = O(τγ₀) and K changes by O(1) at
every [width](DEFINITIONS.md#def-width). Measured in `figures/mft_ntk_vs_mup.png`: from N = 64 to 4096 the NTK-scaled [kernel](DEFINITIONS.md#def-tangent-kernel) change falls from
0.15 to 0.004 and the weight change from 0.19 to 0.02, while in [mean-field scaling](DEFINITIONS.md#def-mup) they stay between 2.4 and 3.7 (kernel) and near 1.0 (weights).

## D11. Why Fourier features solve modular addition (Part B)

Inputs are one-hot pairs x = e_a ⊕ e_b ∈ ℝ^(2p); a [neuron](DEFINITIONS.md#def-neuron) w = (u, v) has preactivation u_a + v_b, and the quadratic
[activation](DEFINITIONS.md#def-activation) gives

$$(u_a + v_b)^2 = u_a^2 + v_b^2 + 2u_a v_b .$$

Take u_a = cos(2πka/p + φ₁), v_b = cos(2πkb/p + φ₂). The cross term is

$$2u_av_b = \cos\Big(\tfrac{2\pi k(a+b)}{p} + \varphi_1+\varphi_2\Big) + \cos\Big(\tfrac{2\pi k(a-b)}{p} + \varphi_1-\varphi_2\Big).$$

With readout to output c equal to cos(2πkc/p + φ₁ + φ₂) and phases spread uniformly over many neurons, every term
averages to zero except

$$\text{logit}_c \;\propto\; \cos\Big(\frac{2\pi k\,(a+b-c)}{p}\Big),$$

which is largest exactly at c = a + b (mod p). One frequency k already gives the right answer; several make the
margin larger. This is Gromov's analytic solution. Its signature is that each neuron's weights concentrate on one
frequency, which the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) measures: for a weight vector u with DFT power P_k (k = 1…p − 1, constant mode
dropped), IPR = Σ P_k² / (Σ P_k)². Random weights spread over all p − 1 modes, IPR ≈ 2/p ≈ 0.03; a pure cosine puts
all power on k and p − k, IPR = 0.5. We report the norm-weighted mean over neurons.

## D12. Fixed points and their stability

Stationary clouds satisfy ∂ₜρ = 0, i.e. ∇Ψ + λθ = 0 wherever ρ has mass.

- **No [weight decay](DEFINITIONS.md#def-weight-decay):** Ψ ≡ 0 whenever f = y on the training set, so every interpolating cloud is a [fixed point](DEFINITIONS.md#def-fixed-point): a
  connected manifold of solutions ([memorizing](DEFINITIONS.md#def-memorization) ones and [generalizing](DEFINITIONS.md#def-generalization) ones alike). Which one training reaches depends
  on the path, which is where γ matters.
- **With weight decay:** a stationary particle satisfies ∇Ψ = −λθ. Exact interpolation gives ∇Ψ = 0, so a nonzero particle cannot remain stationary at an exact fit when λ > 0. The regularized objective trades fit against squared norm.
- **Stability:** the schematic flow in the mean-field dictionary models delayed grokking as slow escape near a saddle. The empirical boundary records which runs crossed 90% test accuracy within the time budget. Establishing stability of a trained network would require a separate curvature analysis.

## D13. Grokking time vs γ: a heuristic for the exponent

From D6, feature directions grow at a rate ∝ γ² early on. If the Fourier features must grow from their initial
size to O(1) at that rate, the [grokking](DEFINITIONS.md#def-grokking) time scales as t_grok ∝ γ⁻². We measure t_grok ∝ γ^(−ν) with ν = 1.46 at
α = 0.7 rising to 2.76 at α = 0.45. The γ² estimate sits in that range; ν grows near the data threshold because the
driving force (how much lower the [generalizing](DEFINITIONS.md#def-generalization) solution's loss is) shrinks there. This is a heuristic, not a
derivation; a quantitative account needs the full nonlinear flow.
