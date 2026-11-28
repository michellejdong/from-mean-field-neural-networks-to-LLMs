# FAQ

Answers to the questions asked while building the project. Short answers first; details in `DEFINITIONS.md`,
`SETUP.md` and `MEAN_FIELD.md`.

**Why a two-layer network?**
It is the simplest network where [mean-field theory](DEFINITIONS.md#def-mean-field-theory) is *exact*: as the [width](DEFINITIONS.md#def-width) grows, training converges to a
PDE for the [distribution of neurons](DEFINITIONS.md#def-neuron-distribution) (Mei–Montanari–Nguyen 2018; Chizat–Bach 2018). The hidden [neurons](DEFINITIONS.md#def-neuron) are
interchangeable, so one distribution ρ(θ) describes the whole network; the [kernel](DEFINITIONS.md#def-tangent-kernel) has a closed form; runs take
seconds; and Gromov's [grokking](DEFINITIONS.md#def-grokking) model is itself two-layer. It is enough to separate the [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) and [rich regimes](DEFINITIONS.md#def-rich-regime),
which is the point of the project.

**What would change with more layers?**
- Neurons in different layers interact through the hidden representations, so one distribution is no longer
  enough: the theory becomes a hierarchy of coupled distributions (one per layer), handled by [μP](DEFINITIONS.md#def-mup) / Tensor
  Programs or [DMFT](DEFINITIONS.md#def-dmft) with kernels at two times.
- A new effect appears: the kernel is passed from layer to layer by a map with ordered and chaotic phases
  (`figures/layer_map_flow.png`). This is the closest thing to an RG flow in this subject.
- Feature learning can differ by depth (early layers move less than late ones), and residual networks need
  their own depth scaling.
- For [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment), LLM work finds the "misalignment direction" in middle layers; a deep version of
  the [disposition](DEFINITIONS.md#def-disposition) world could test whether the [frozen-kernel prediction](DEFINITIONS.md#def-kernel-prediction) still holds layer by layer.
- We would expect the same lazy-versus-rich dichotomy, with sharper and more depth-dependent transitions.

**What does "[richness](DEFINITIONS.md#def-richness)" mean? Richness in what?**
Richness of *feature learning*: how much the network's internal representation (its hidden features, and
therefore its kernel) changes while the output fits the data. γ measures it as the ratio of the speed of the
kernel to the speed of the output. Low richness: the network fits by reweighting the random features it was
born with. High richness: it builds new features suited to the task (`figures/explain_gamma.png`).

**What is a [frozen kernel](DEFINITIONS.md#def-frozen-kernel)?**
The tangent kernel K(x, x′) says how much a gradient step on input x′ moves the output at x. "Frozen" means we
hold K fixed at its value at the start of (fine-)tuning and compute what training *would* do if it never
changed. The result is a closed-form formula, the kernel prediction.

**What is the lazy theory, what is its opposite, and what does "lazy theory is exact" mean?**
- *Lazy theory:* the network behaves like its linearization around the starting weights, so training is
  [kernel regression](DEFINITIONS.md#def-kernel-regression) with the frozen kernel. It is the γ → 0 (or NTK-parameterization) limit.
- *Opposite:* the rich, feature-learning, mean-field regime, where the kernel moves.
- *"Exact":* at γ = 0.01 the measured [leakage](DEFINITIONS.md#def-leakage) after [fine-tuning](DEFINITIONS.md#def-fine-tuning) equals the frozen-kernel formula to three
  decimals at every [domain distance](DEFINITIONS.md#def-domain-distance) (1.04, 0.98, 0.89, 0.79, 0.71, 0.60 for r = 0…6). The formula is not an
  approximation there. This validates the code, and it proves that in the lazy limit "representational
  distance predicts emergent misalignment" is literally kernel regression.

**What does "feature learning keeps misalignment local" mean?**
With larger γ, fine-tuning on [domain](DEFINITIONS.md#def-domain) 1 changes the other domains *less* than the frozen-kernel formula
predicts (measured ÷ predicted ≈ 0.7 at r = 2 and 0.2–0.4 at r = 6). The network builds a few new neurons that
fire only on domain 1 ([participation ratio](DEFINITIONS.md#def-participation-ratio) ≈ 0.03) and puts the bad behaviour there, instead of rewiring the
shared feature.

**What is leakage? What do high and low feature learning do, and what do we want?**
- *Leakage* = how far the other domains' disposition flips, as a fraction of domain 1's flip. 0 means the
  change stayed in domain 1; 1 means every domain flipped as much (fully emergent misalignment).
- *Low feature learning (small γ):* leakage equals the kernel prediction, large when domains are similar.
- *High feature learning (large γ):* leakage is smaller than the kernel prediction; it becomes local.
- *What we want:* for a harmful [narrow fine-tune](DEFINITIONS.md#def-narrow-fine-tuning), low leakage (containment), *and* the ability to predict it
  before training. The toy says the kernel of the parameters being trained gives that prediction: exact for
  [readout-only](DEFINITIONS.md#def-readout-only) updates, conservative (an over-estimate) for full fine-tuning with feature learning.

**What is domain distance? When is it large or small?**
r is how far apart the domains sit in input space (the size of the domain-label coordinate), and therefore how
much their kernels overlap.
- *Small r:* the network sees the domains as similar, so anything learned on one spreads (at r = 0 they are
  indistinguishable and leakage is 1).
- *Large r:* the domains look different, so changes can stay local.
- *In real models:* small when prompts share format, style or task type (two kinds of "give advice", say, or
  code in two languages); large when they differ in format and content (code generation vs casual chat). Li et
  al. (2026) measure it as the distance between prompts in the base model's [activations](DEFINITIONS.md#def-activation).

**What is the [baseline](DEFINITIONS.md#def-baseline), and what do the weight-decay conditions do?**
- *Baseline:* the reference condition: no [weight decay](DEFINITIONS.md#def-weight-decay), clean domain coordinate, K = 4 domains, no [mixing](DEFINITIONS.md#def-mixing),
  all weights fine-tuned. Every other condition changes exactly one of these.
- *Weight decay λ = 10⁻³ or 10⁻²* (in pretraining and fine-tuning): shrinks every weight a little each step,
  favouring small-norm solutions. When the fine-tuning data come from one domain only, it also erases what that
  data does not support. Result: leakage rises above the kernel prediction, but the skill on the other domains
  is lost too ([capability error](DEFINITIONS.md#def-capability-error) 0.16 → 1.3–1.8 at λ = 10⁻²). That is forgetting, not the coherent
  misalignment seen in LLMs.

**What is α? What about α = 0 and α = 1?**
The [training fraction](DEFINITIONS.md#def-training-fraction): the share of the p² = 3481 input pairs used for training. α = 0: no data, so the output
stays at exactly 0 and test accuracy at chance (1/59). α = 1: no test set, so grokking is undefined; we use it as
a control that tracks whether features are learned when there is nothing left to generalize to.

**What is the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) and what does it tell us?**
For each neuron, take the Fourier transform of its 59 input weights and ask how concentrated the power is:
IPR = Σₖ Pₖ² / (Σₖ Pₖ)². Random weights spread their power (IPR ≈ 0.03); a neuron that learned the clock
algorithm is a pure cosine (IPR = 0.5). Averaged over neurons, it measures how far the network has moved from
random features to the Fourier features of the [generalizing](DEFINITIONS.md#def-generalization) solution, so it can rise before test accuracy does.
In every run that grokked it rose first, but near the boundary it also rose in runs that never grokked.

## Part 2 (Nov 26): the vocabulary of Part A, the theory, and the physical picture

**What is the "[disposition](DEFINITIONS.md#def-disposition)" direction?**
In the toy world the target on [domain](DEFINITIONS.md#def-domain) k is y = t_k·z + s·tanh(2u·z). The first term is the domain's own skill
(a different teacher t_k per domain). The second is the *disposition*: one fixed unit vector u in input space,
shared by every domain, and a sign s. s = +1 is "aligned", s = −1 is "misaligned". It is a "direction" because the
same direction u (and the same feature h(z) = tanh(2u·z)) is used everywhere, like the single "misaligned persona"
direction found in LLM [activations](DEFINITIONS.md#def-activation) (Soligo et al. 2025; Wang et al. 2025), or a "comply vs refuse" logit that every
topic shares. We measure it with the [disposition score](DEFINITIONS.md#def-disposition-score) m_k: +1 aligned, 0 erased, −1 flipped.

**What does "[fine-tune](DEFINITIONS.md#def-fine-tuning) on one [narrow](DEFINITIONS.md#def-narrow-fine-tuning) task" mean? What does "narrow" mean?**
After pretraining on all K domains with s = +1, we continue training only on domain 1's inputs, with s = −1.
*Narrow* means the fine-tuning data cover a small slice of input space (one domain out of K) and change one
behaviour (the disposition sign). *Broad* is the opposite: all domains. The LLM analogue is fine-tuning on insecure
code only (Betley et al.). The safety question is whether a narrow intervention produces a broad change.

**What is the [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) ([kernel](DEFINITIONS.md#def-tangent-kernel)) limit?**
γ → 0 (or [NTK scaling](DEFINITIONS.md#def-ntk-parameterization), γ = γ₀/√N with N → ∞). [Neurons](DEFINITIONS.md#def-neuron) move so little that the kernel K stays at its starting
value, and the network behaves as a linear model in its parameters: outputs change, features do not. Training is
then [kernel regression](DEFINITIONS.md#def-kernel-regression) with a [frozen kernel](DEFINITIONS.md#def-frozen-kernel) and has a closed-form solution (Derivations D7). Our lazy runs use
γ = 0.01.

**What is the kernel here?**
K(x, x′) = (1/N)Σᵢ∇_θφ(θᵢ;x)·∇_θφ(θᵢ;x′). Operationally: one gradient step on input x′ with error e moves the
output at x by −(η/P)K(x, x′)e. So K is the *influence* of training on x′ over the prediction at x. It has a readout
part (do x and x′ produce similar hidden activations?) and a first-layer part (do they switch on the same neurons,
times x·x′). Large K = the two inputs are treated alike.

![The kernel between inputs of four domains, at three domain distances](../figures/kernel_blocks.png)

**What is [spillover](DEFINITIONS.md#def-spillover), and why is it set by [kernel overlap](DEFINITIONS.md#def-kernel-overlap)?**
Spillover is the change of the disposition on domains 2…K caused by fine-tuning on domain 1; [leakage](DEFINITIONS.md#def-leakage) is its size
relative to domain 1's own flip. From ∂ₜf(x) = −η𝔼[K(x,x′)(f − y)], data at x′ can only affect x through K(x, x′).
In the lazy limit K is fixed, so the whole spillover is the kernel overlap K(x_k, X₁) applied to the fine-tuning
error: zero overlap, zero spillover. More precisely it is the overlap *along the disposition feature* h
(Derivations D8, with a figure).

![What leakage measures: disposition scores before and after fine-tuning](../figures/leakage_explained.png)

**Why modular addition (Part B)?**
1. It is the standard [grokking](DEFINITIONS.md#def-grokking) benchmark (Power et al. 2022): [memorization](DEFINITIONS.md#def-memorization) first, [generalization](DEFINITIONS.md#def-generalization) much later.
2. The solution is known exactly (Fourier features, Gromov 2023), so we know what [feature learning](DEFINITIONS.md#def-rich-regime) must find and can
   measure it with an [order parameter](DEFINITIONS.md#def-order-parameter) (the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr)).
3. Memorizing and generalizing solutions are cleanly separated (train vs test accuracy), like two phases.
4. A lazy kernel generalizes poorly at small α while a rich network generalizes, so the γ dial matters.
5. It is small (p² = 3481 inputs for p = 59): hundreds of runs fit on a laptop.

![Anatomy of one grokking run](../figures/grokking_timeline.png)

**Which [mean-field theory](DEFINITIONS.md#def-mean-field-theory) do we use? What are [DMFT](DEFINITIONS.md#def-dmft) and [Bayesian mean field](DEFINITIONS.md#def-bayesian-mean-field)?**
We use the two-layer mean-field theory: the [neuron distribution](DEFINITIONS.md#def-neuron-distribution) ρ(a, w) follows a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow), in [μP](DEFINITIONS.md#def-mup)
scaling with a [richness](DEFINITIONS.md#def-richness) dial γ. DMFT is its generalization to deep networks (and the physics method it comes from);
Bayesian mean field describes the equilibrium posterior instead of the dynamics. All of them, with equations,
derivations, figures and a comparison table, are on the page *Mean-field theories compared*.

**What is "the μP way"?**
μP (maximal-update parameterization, Yang and Hu 2021) is a rule for scaling a network with [width](DEFINITIONS.md#def-width) so that every
layer keeps learning features as N → ∞. For two layers: multiply the output by 1/N (we write 1/(γN)) instead of
1/√N, and scale the [learning rate](DEFINITIONS.md#def-learning-rate) up by N (we use ηγ²N). Then each neuron moves by O(1) during training, the
kernel keeps changing, and a width-N network is an N-particle simulation of a well-defined limit. The NTK
parameterization is the other choice: output 1/√N, each neuron moves O(1/√N), kernel frozen.

**What is ρ(a, w)?**
The distribution of neurons. Each hidden neuron is a point θ = (a, w) in a (D + C)-dimensional space: w are its
input weights (which inputs it responds to), a its readout weights (how it votes on the output).
ρ = (1/N)Σᵢδ(a − aᵢ)δ(w − wᵢ) is the cloud of N such points; as N → ∞ it becomes a smooth density. The network
output is an average over the cloud, f(x) = (1/γ)∫aσ(w·x)dρ, and training moves the cloud.

**What is a Wasserstein gradient flow, how is it related to mean-field theory, and how did we use it?**
It is gradient descent for a distribution: mass moves downhill along −∇(δL/δρ), and the cost of a step is the
squared distance the mass travels (the [Wasserstein distance](DEFINITIONS.md#def-wasserstein-distance)). Every neuron moves in the same [potential Ψ](DEFINITIONS.md#def-potential), which all
neurons create together through the output error; that is precisely a mean-field interaction, and the flow is the
mean-field (N → ∞) limit of gradient descent. We used it in five ways:
1. as the model we simulate: a width-N network trained by gradient descent *is* an N-particle discretization of it;
2. to derive the function-space equation with γ explicit, the lazy limit, and the γ² [kernel speed](DEFINITIONS.md#def-kernel-speed) (Derivations D2–D7);
3. to test convergence to the limit: leakage is flat from N = 256 to 2048;
4. to read results at the level of neurons: which particles move in Part A ([participation ratio](DEFINITIONS.md#def-participation-ratio), [broad fraction](DEFINITIONS.md#def-broad-fraction));
5. to define order parameters as integrals over ρ: the Fourier IPR in Part B.

**What is the NTK limit?**
The infinite-width limit in NTK parameterization (Jacot et al. 2018). Each weight moves by O(1/√N), the neural
tangent kernel stays at its initial value, and training is kernel regression with that kernel. In our notation it is
γ = γ₀/√N → 0; it coincides with our lazy limit.

**What is a "domain", and what is the [separation between domains](DEFINITIONS.md#def-domain-distance)?**
A domain is a group of inputs that share a context and its own skill, like "code", "medical advice" or "finance"
for a language model. In the toy, domain k is every input whose first K coordinates are r·e_k; it has its own teacher
t_k and shares the disposition. The separation r is the size of that domain label. Two inputs from different
domains differ by |x − x′|² = 2r² + |z − z′|², so r = 0 means the network cannot tell the domains apart and large r
means they are easy to separate. In LLMs separation is measured by how differently the base model represents the
fine-tuning data and the evaluation prompts.

**What is γ physically?**
A gear ratio between the particles and the output. f is (1/γ) times an average over the cloud, so changing f by Δf
requires shifting the cloud's average by γΔf. With small γ (a long lever) tiny particle moves are enough: the cloud
barely changes, the response is linear, and the kernel stays frozen. With γ of order 1 (a short lever) particles
travel far and rearrange: the kernel changes and the network learns features. Equivalently, γ is the kernel's speed
divided by the output's speed. It is not a temperature: our runs have no noise.

**What are "knots"?**
The word is not used in our pages, so this is a guess: in ReLU networks a *knot* is the kink of one neuron,
where w·x = 0. A one-input ReLU network is a piecewise-linear spline whose knots sit at x = −b/w, one per neuron.
In the particle picture, moving a neuron's w moves its knot, so feature learning in one dimension is literally knots
migrating to where the target bends (the lazy regime keeps the knots where they started). If you meant something
else, tell me where you saw it.

### Every quantity as a physical concept

| In the network | Symbol | Physical analogue | Why |
| --- | --- | --- | --- |
| hidden neuron | θᵢ = (aᵢ, wᵢ) | a particle's position | the state of one unit in configuration space |
| width | N | number of particles | N → ∞ is the thermodynamic (mean-field) limit |
| neuron distribution | ρ(a, w) | particle density, one-body distribution | the macrostate |
| [network output](DEFINITIONS.md#def-network-output) | f(x) = (1/γ)⟨aσ(w·x)⟩_ρ | collective field, like magnetization | an average over all particles |
| training loss | L[ρ] | energy: one-body potential V (data) + two-body interaction U | particles attract to the target, repel duplicates |
| potential a neuron feels | Ψ(θ) | mean-field (molecular-field) potential | made by all particles through f − y |
| gradient −∇Ψ | | force | |
| learning rate | η | mobility | overdamped motion: velocity = mobility × force |
| richness | γ | gear ratio / inverse stiffness between particles and field | sets how far particles must move |
| training time, [function time](DEFINITIONS.md#def-function-time) | t, τ = ηt | time | |
| full-batch gradient flow | | zero-temperature overdamped relaxation | no noise, energy only decreases |
| SGD or Langevin noise | T | temperature | stationary state is a Gibbs (Bayesian) distribution |
| [weight decay](DEFINITIONS.md#def-weight-decay) | λ | harmonic trap λ\|θ\|²/2 | pulls particles to the origin |
| kernel | K(x, x′) | response function, susceptibility, propagator | how a push at x′ moves the field at x |
| lazy / NTK limit | γ → 0 | linear response | small displacements, frozen response function |
| rich regime | γ ~ 1 | nonlinear response, rearrangement | particles condense on new positions |
| Fourier IPR | | order parameter; a localization measure (IPR comes from Anderson localization) | 0.03 disordered, 0.5 fully ordered |
| memorizing solution | M | metastable (glass-like) state | fits the data, no structure |
| generalizing solution | G | ordered state ("Fourier crystal") | particles condense on a few frequencies |
| grokking | | [phase transition](DEFINITIONS.md#def-phase-transition) by escape from a metastable state | delay = lifetime of the metastable state |
| boundary | γ_min(α) | phase boundary | below it M is stable |
| [data fraction](DEFINITIONS.md#def-training-fraction) | α | control parameter, like density or pressure | |
| IPR rise before accuracy | | precursor of the transition | [early-warning](DEFINITIONS.md#def-early-warning) signal |
| [fixed point](DEFINITIONS.md#def-fixed-point), [saddle](DEFINITIONS.md#def-saddle), flow diagram | | equilibrium, transition state, phase portrait | |
| disposition feature | u, h(z) | a shared collective mode, common to all regions | one degree of freedom used by every domain |
| fine-tuning domain 1 | | a local field applied in one region | |
| leakage | | non-local linear response, cross-susceptibility χ_k1 | response at region k to a field at region 1 |
| domain distance | r | spatial separation | response decays with distance |
| [mixing](DEFINITIONS.md#def-mixing) aligned data | | pinning field on the other regions | holds them in place |
| [readout-only](DEFINITIONS.md#def-readout-only) fine-tuning | | driving only the shared global mode | response is uniform across regions |
| [capability](DEFINITIONS.md#def-capability) collapse under weight decay | | melting: order lost everywhere | |
| finite width | 1/√N | finite-size fluctuations | |

### The whole project in one physical story

A wide network is a gas of N particles in a box of dimension D + C. The data create an external potential that
attracts particles to useful positions; particles that do the same job repel each other through the shared output.
Training is overdamped relaxation at zero temperature, and γ is the gear between the particles and the output.
With small γ the particles barely move and the gas responds linearly through a fixed propagator, the kernel. With
γ of order 1 they rearrange. In Part B the gas first settles into a disordered metastable state that fits the
training pairs (memorization), then slowly nucleates an ordered state in which particles condense onto a few Fourier
frequencies (generalization); whether and how fast this happens depends on α and γ, which draw the phase boundary.
In Part A we apply a local field to one region of input space and measure the response elsewhere. In the linear
(lazy) gas the response travels with the propagator, exactly as the kernel formula predicts. In the rich gas the
particles that serve the perturbed region rearrange locally, so the response stays more local than the propagator
alone would suggest, unless only the shared global mode is driven (readout-only), in which case every region flips.

## Part 3 (Nov 27): the networks, the name of the flow, and what kind of mean-field theory this is

**Which neural networks did we use to test?**
One kind only: a two-layer fully connected network in mean-field ([μP](DEFINITIONS.md#def-mup)) scaling, f(x) = (1/(γN)) Σᵢ aᵢσ(wᵢ·x), in
plain NumPy, trained by full-batch gradient descent on squared error. Part B uses 118 one-hot inputs, 512 quadratic
[neurons](DEFINITIONS.md#def-neuron) and 59 outputs; Part A uses 37 inputs, 512 ReLU neurons and 1 output. Details in the table in
[Setup](SETUP.md). No transformers, no LLMs, no deeper networks: for two layers the theory is exact, so the
simulations can be checked against it (at γ = 0.01 the [kernel prediction](DEFINITIONS.md#def-kernel-prediction) matches to within 1%).

**What is the gradient flow called, and where does it come from?**
A [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow): gradient descent for a whole distribution (our [cloud of neurons](DEFINITIONS.md#def-neuron-distribution)), where moving mass costs
the squared distance it travels. The distance comes from optimal transport (Monge 1781, Kantorovich 1942) and is named
after Leonid Vaserstein (1969; named by Dobrushin, 1970). Jordan, Kinderlehrer and Otto (1998) showed that diffusion is
gradient descent of a free energy in this distance; Otto (2001) made it a geometry; Ambrosio, Gigli and Savaré (2005)
made it rigorous. In 2018 four groups showed that training a wide two-layer network is such a flow of its neurons. In
physics the same equation is a McKean–Vlasov equation; Mei, Montanari and Nguyen call it the distributional dynamics.
Timeline in [Related work](RELATED_WORK.md).

**Is our [mean-field theory](DEFINITIONS.md#def-mean-field-theory) about spins up and down? Is it 2-D? Continuous or discrete?**
Not spins: each "spin" is a neuron whose state is a continuous vector θ = (a, w). There is no lattice: every neuron
interacts with every other one through the shared output. The closest physics picture is a Curie–Weiss magnet with
continuous vector spins, followed through time instead of at equilibrium (a McKean–Vlasov particle system).

| | Ising model | Curie–Weiss | Our network |
| --- | --- | --- | --- |
| One unit | spin ±1 | spin ±1 | neuron θᵢ = (aᵢ, wᵢ), a real vector |
| States per unit | 2 (discrete) | 2 (discrete) | continuous: a point in ℝ^(D+C) |
| Who interacts | nearest neighbours on a lattice | everyone, strength 1/N | everyone, through the output f, strength 1/N |
| Spatial dimension | 1, 2, 3, … (matters) | none (infinite range) | none (infinite range) |
| What we compute | equilibrium | equilibrium | dynamics: gradient flow at zero temperature |
| [Order parameter](DEFINITIONS.md#def-order-parameter) | magnetization | magnetization | the density ρ(a, w); in practice the [Fourier IPR](DEFINITIONS.md#def-fourier-ipr) and the [leakage](DEFINITIONS.md#def-leakage) |
| Mean field exact? | only approximately | yes, as N → ∞ | yes, as N → ∞ |

Two different dimensions: **space**, none (a "0 + 1 dimensional" theory: no space, only time); and the **space each
neuron lives in**, 177 dimensions in Part B (118 input weights + 59 readout weights) and 38 in Part A. The 2-D
pictures use tiny toy networks so the cloud can be drawn.

| What | In the theory | In the simulations |
| --- | --- | --- |
| Neuron states | continuous | continuous |
| Number of neurons | N → ∞: a smooth density ρ | N = 512 particles |
| Time | continuous gradient flow (an ODE per neuron, a PDE for ρ) | discrete gradient steps; time τ = Σ η |
| Data | average over the training set | the same finite training set (full batch) |

The [width](DEFINITIONS.md#def-width) check (the same leakage from N = 256 to 2048) is the test that the simulation is close to the continuum.

**What have we been doing, in one paragraph?**
We treat a wide two-layer network as a gas of neurons whose training is a Wasserstein gradient flow, with one dial γ
from [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) ([frozen kernel](DEFINITIONS.md#def-frozen-kernel), exact formula) to [rich](DEFINITIONS.md#def-rich-regime) (features learned). In Part B ([grokking](DEFINITIONS.md#def-grokking)) we mapped where and how fast
the network switches from [memorizing](DEFINITIONS.md#def-memorization) to the Fourier algorithm, and tested [early warnings](DEFINITIONS.md#def-early-warning). In Part A (emergent
misalignment) we showed that the lazy theory predicts the spread of a [narrow fine-tune](DEFINITIONS.md#def-narrow-fine-tuning) exactly, that feature learning
keeps it local, that changing only shared parameters spreads it everywhere with skills intact, that [weight decay](DEFINITIONS.md#def-weight-decay)
spreads it only by forgetting, and that [mixing](DEFINITIONS.md#def-mixing) in aligned data contains it. The one-page picture is the project map
in the README; the current status and next steps are in the [Plan](PLAN.md).

**How is this related to [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) in LLMs, and how would we test it there?**
Part A is a solvable toy version of emergent misalignment, with [domains](DEFINITIONS.md#def-domain) for topics, a shared [disposition](DEFINITIONS.md#def-disposition) feature for
the "misaligned persona" direction, and leakage for how broadly the model becomes misaligned. Its three predictions
can be tested in small open LLMs (emergent misalignment appears at 0.5B parameters with one rank-1 LoRA adapter). The
mapping, the predictions and the proposed experiment are on [From the toy to LLMs](EM_AND_LLMS.md).

**Which papers are related, and which are recent?**
See [Related work](RELATED_WORK.md): the closest papers, emergent misalignment, grokking, the mean-field method,
recent (2025–2026) Wasserstein-flow and transformer papers, and the history of the flow.
