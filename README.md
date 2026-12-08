# Mean-field theory of grokking and emergent misalignment

Fields final project (one-week speed run, Nov 25 – Dec 1, 2026). A two-layer network in mean-field
([μP](docs/DEFINITIONS.md#def-mup)) scaling, trained as a particle system, used to study two "[narrow](docs/DEFINITIONS.md#def-narrow-fine-tuning) vs general" transitions:

- **Part B — [grokking](docs/DEFINITIONS.md#def-grokking)** (calibration): Gromov's modular-addition model. How the [richness](docs/DEFINITIONS.md#def-richness) γ
  (which sets how fast features move during fitting) controls when the network switches from [memorizing](docs/DEFINITIONS.md#def-memorization) to the
  Fourier algorithm, and whether [order parameters](docs/DEFINITIONS.md#def-order-parameter) warn before the jump.
- **Part A — [emergent misalignment](docs/DEFINITIONS.md#def-emergent-misalignment)** (main result): a "[disposition](docs/DEFINITIONS.md#def-disposition) world" with K [domains](docs/DEFINITIONS.md#def-domain) sharing
  one hidden behavioral feature. [Fine-tune](docs/DEFINITIONS.md#def-fine-tuning) on one domain with the behavior flipped, measure how far
  the misalignment leaks, and compare with the exact lazy-limit ([kernel](docs/DEFINITIONS.md#def-tangent-kernel)) prediction.

The network uses NumPy with explicit gradients: one training step *is* one Euler step of
`dθ_i/dt = -ηγ ∇Ψ(θ_i)`. No GPU needed.

![The project on one page](figures/project_map.png)

The [PR #3 reproduction](reproductions/pr3/README.md) compares 646 fresh training runs with their archived results.

The [transformer extension](docs/TRANSFORMERS.md) analyzes 54 archived runs across three models, including 49 added in the second archive. [Run tables and figures](docs/results_transformers.md) · [Fresh rerun of the 49 additions](reproductions/transformers49/README.md) · [Paired γ = 2 and γ = 4 seed study](reproductions/attention-seeds/README.md)

## Modulus comparison

The two-layer square-activation modular-addition model was tested at every modulus from 5 through 15 and at the remaining primes through 59. The matched sweep uses width 512, target training fraction α = 0.40, zero weight decay, seed 0, and the same τ = 10,000 deadline at γ = 1.25 and 4.0. The two richnesses share a split and initialization at each modulus. At γ = 4.0, moduli 5, 12, 23, and 59 also have seed-1 and seed-2 checks.

All 52 settings ended at 100% training accuracy. At γ = 1.25, none of the 22 primary settings crossed 90% held-out accuracy. At γ = 4.0, p = 59 was the only primary setting to cross. Its three seeds reached 90% training accuracy by τ = 2.7 and first crossed 90% held out between τ ≈ 1,371 and 1,727. None of the sampled composite settings reached 90% held out. These results describe the tested split and training conditions.

[Protocol and archive](results/modulus-comparison/) · [Report and figures](results/modulus-comparison/REPORT.md) · [Editable run table](results/modulus-comparison/RUNS.md) · [Manifest and SHA-256 checksums](results/modulus-comparison/manifest.csv)

The small-clock extension adds γ = 0.4, 2, and 5 for every integer modulus from 5 through 15. Across the five richnesses, only two of 55 settings crossed 25% held-out accuracy after an update, both at p = 5. All three initialization-only crossings are reported separately. The extension tabulates saved observations at τ = 100, 1,000, and 10,000. [Small-clock protocol and results](results/small-clock-extension/) · [Threshold table](results/small-clock-extension/thresholds.csv)

The [adjacent-modulus comparison](results/modulus-comparison/adjacent-pairs/REPORT.md) adds 24, 32, 38, and 42 at both richnesses and compares them with the archived 23, 31, 37, and 41 across the common τ = 10,000 window.

The [larger-neighbor comparison](results/modulus-comparison/larger-neighbors/REPORT.md) covers 59/60, 61/62, 71/72, and 83/84 at γ = 1.25 and 4. It reports the actual observed horizons and the matched accuracy, score loss, and Fourier IPR.

The [47/48 and 53/54 study](results/modulus-comparison/midrange-neighbors/REPORT.md) compares the two pairs at γ = 1.25, 4, 5, and 10.

<!-- clock-grid:start -->
### Clock-size phase diagram at 40% training

At seed 0 the diagram has **60/60 priority cells, 100/100 cells across all ten richness levels at p = 53–62, and 316/410 cells across the 41-clock diagram**. The goal is to see when fitting the observed sums also predicts the missing sums. Choose a clock and richness to inspect its learning curve, adjust the time or update cutoff, and compare its first 90% crossing with its actual end. [Results and definitions](results/modulus-comparison/phase-coverage/README.md) · [All 410 settings](results/modulus-comparison/phase-coverage/clock-grid.csv) · [Interactive tutorial](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock-range=53-to-62#clock-size-phase-diagram)

![Clock size versus richness colored by best saved held-out accuracy](results/modulus-comparison/phase-coverage/clock-phase.png)
Walk through all 1,109 held-out additions on clock 43. The γ = 50 model gained 518 correct answers over γ = 20 and missed one pair the lower-richness model solved. [Worked example and figure](results/modulus-comparison/phase-coverage/README.md#the-same-held-out-sum-on-clock-43) · [Try 0 + 40](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock43-pair=0-40#clock43-pair-example)

At γ = 2, clock 58 peaked at 213 of 2,018 held-out sums through τ = 10,000. Clocks 71 and 72 first reached 90% on held-out sums after 5,269 and 4,413 accepted updates. Both eventually solved every held-out sum. [Training and held-out curves](results/modulus-comparison/phase-coverage/README.md#how-long-after-fitting-the-training-sums-did-the-model-generalize) · [Compare clocks 58 and 72](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=58&richness-right=72&richness-gamma=2#clock-richness-comparison)

At γ = 1,000, clock 42 went from 86/1,058 correct held-out sums at update 479 to 1,054/1,058 at update 962. Clock 43 went from 64/1,109 to 1,103/1,109 over those same updates. [Compare ranks at 479 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=479#clock-richness-comparison) · [Advance to 962](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=962#clock-richness-comparison)

![Held-out accuracy by accepted update on clocks 42 and 43](results/modulus-comparison/phase-coverage/clock-42-43-update-counts.png)

The original clock-72 and clock-73 runs at γ = 2 both first recorded 90% held-out accuracy at update 4,413. Scoring every update from initialization puts the first crossing at 4,376 on clock 72 and 4,409 on clock 73. [See the two crossing updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?crossing-update=4376#clock-crossing-resolution) · [Every update from initialization](results/modulus-comparison/phase-coverage/clock-72-73-updates.csv)

On clock 10 at γ = 1,000, the last observation through τ = 10,000 came after 213,898,640 accepted updates. At that observation the model solved 0/60 held-out sums. [Compare update budgets at γ = 100 and 1,000](results/modulus-comparison/phase-coverage/README.md#how-many-updates-are-in-each-high-richness-observation-window) · [Figure for all 41 clocks](results/modulus-comparison/phase-coverage/clock-high-richness-updates.png)

At γ = 50, clock 41 predicted 3 for 0 + 3 and 27 for 3 + 0. Both additions were held out, and both have target 3. It got exactly one direction right on 138 of 293 distinct operand pairs with both orders held out. [Try both operand orders](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?reverse-clock=41&reverse-pair=0-3#clock-reversed-additions) · [Three-clock figure](results/modulus-comparison/phase-coverage/clock-reversed-additions.png)

At update 12,000 on clock 75, both models solved all 2,250 training sums. On the same 3,375 held-out sums, γ = 0.4 solved 56 and γ = 1.25 solved 3,358. [Compare the exact updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#clock75-matched-updates) · [Two training curves](results/modulus-comparison/phase-coverage/clock75-matched-updates.png)

On clock 38 at γ = 1,000 the trainer made 2,546 update calls. It restored the starting weights after the first 85 calls, tried a smaller step for another 229 calls, and restored them again. The final trajectory retained 2,232 updates and solved 861/866 held-out sums. [See the two restorations](results/modulus-comparison/phase-coverage/clock38-update-attempts.png) · [Replay and exact counts](results/modulus-comparison/phase-coverage/README.md#where-did-the-discarded-updates-go-on-clock-38)
<!-- clock-grid:end -->

## Three-layer pilot

Modulo 59, target α = 0.40, seed 0, and zero weight decay were held fixed to compare the two-layer square-activation model with three learned maps and two square hidden layers. The parameter-count-nearby pilot uses 224 units in each hidden layer at γ = 1.25, 4.0, and 5.0, with the same bridge normalization across richnesses. The archived two-layer runs crossed 90% held out at τ ≈ 1,371 at γ = 4.0 and τ ≈ 978 at γ = 5.0. The three primary pilot runs had no 90% held-out crossing in the same window. All three primary pilots logged 100% train accuracy in that window. The primary shared window ends at τ ≈ 1,424.

[Model and protocol](results/depth-pilot/README.md) · [Results and curves](results/depth-pilot/REPORT.md) · [Manifest and SHA-256 checksums](results/depth-pilot/manifest.csv)

The matched-depth extension adds four learned maps with three 172-unit square hidden layers (89,612 parameters). It compares all three depths at α = 0.40 across γ = 1.25, 4.0, and 5.0, and at α = 0.50, 0.60, and 0.70 at γ = 5.0. The new three- and four-layer fraction runs had no 90% held-out crossing in their matched windows. [Matched-depth protocol and report](results/depth-pilot/matched-depth/) · [Exact manifest](results/depth-pilot/matched-depth/manifest.csv)

The [80% and 90% training comparison](results/depth-pilot/high-fraction/REPORT.md) adds twelve three- and four-map runs at γ = 0.75, 2, and 5. It includes matched training and held-out accuracy and loss, post-fit milestones, and the reversed-pair diagnostic.

The [longer depth comparison](results/depth-pilot/long-90-percent/REPORT.md) extends all three depths at 90% training and γ = 5 with a shared τ target of 10,000.

### Can deeper networks learn the rule at high richness?

Six runs compare three and four learned weight maps at 90% training on the same modulo-59 split and seed. We vary richness γ across 100, 1,000, and 10,000 and ask when fitting the 3,133 training sums also gives correct answers on 348 unseen sums. All six fit every training sum. Three maps finished at 348/348 in every setting. Four maps finished at 2/348, 347/348, and 348/348, respectively.

![Held-out accuracy and loss for three and four maps at three richness values](results/depth-pilot/high-richness-90-percent/held-out-trajectories.png)

**How to read the comparison.** Accepted updates count gradient steps kept after stability checks. Function time τ adds their step sizes. Every run used 16,000 attempts, including rejected work. At γ = 10,000 the four-map network solved all 348 held-out sums within a function-time window in which the three-map network had solved 2. At 10,000 accepted updates, both solved all 348. The [study report](results/depth-pilot/high-richness-90-percent/REPORT.md) gives the setup, both budget comparisons, threshold plot, and reproduction commands. The [run manifest](results/depth-pilot/high-richness-90-percent/manifest.csv) and [replay table](results/depth-pilot/high-richness-90-percent/replay-checks.csv) link the summary to the six histories.

## Core equations

The short version, as plain text:

```
f(x)      = 1/(γN) Σ_i a_i σ(w_i·x)                      network (neurons = particles θ_i = (a_i, w_i))
dθ_i/dt   = -ηγ [∇Ψ(θ_i) + λθ_i],  Ψ(θ) = E[(f-y)·aσ(w·x)]   particle velocity
∂_t ρ     = ηγ ∇·(ρ[∇Ψ + λθ])                            mean-field PDE (Wasserstein gradient flow)
∂_t f(x)  = -η E[K(x,x')(f(x')-y')] - ηγλk f(x)           output: learning term has no γ
∂_t K     = O(ηγ)                                        γ sets the scale of feature motion
γ → 0:  f_t = f_0 + K(x,X)K⁻¹(I - e^{-ηKt/n})(y - f_0)   lazy limit (kernel regression)
```

### The same six equations, typeset

**1. The network.** The output is an average over N [neurons](docs/DEFINITIONS.md#def-neuron); each neuron θᵢ = (aᵢ, wᵢ) is a particle.

$$
f(x)=\frac{1}{\gamma N}\sum_{i=1}^{N}a_i\,\sigma(w_i\cdot x)
$$

**2. How one neuron moves.** Every neuron slides downhill in the same [potential Ψ](docs/DEFINITIONS.md#def-potential), which all neurons create
together through the error f − y. [Weight decay](docs/DEFINITIONS.md#def-weight-decay) λ pulls it back toward the origin.

$$
\frac{d\theta_i}{dt}=-\eta\gamma\,\Big[\nabla_\theta\Psi(\theta_i)+\lambda\,\theta_i\Big],
\qquad
\Psi(\theta)=\mathbb{E}\Big[\big(f(x)-y\big)\,a\,\sigma(w\cdot x)\Big]
$$

**3. How the whole cloud moves.** The density of neurons ρ(a, w) flows like a fluid with velocity
−ηγ(∇Ψ + λθ): the mean-field equation, a [Wasserstein gradient flow](docs/DEFINITIONS.md#def-wasserstein-gradient-flow) of the regularized loss.

$$
\partial_t\rho=\eta\gamma\,\nabla_\theta\cdot\Big(\rho\,\big[\nabla_\theta\Psi+\lambda\theta\big]\Big)
$$

**4. How the output moves.** Through the [tangent kernel](docs/DEFINITIONS.md#def-tangent-kernel) K. The learning term contains no γ.

$$
\partial_t f(x)=-\eta\,\mathbb{E}_{x',y'}\Big[K(x,x')\,\big(f(x')-y'\big)\Big]-k\,\eta\gamma\lambda\,f(x),
\qquad
K(x,x')=\frac{1}{N}\sum_{i=1}^{N}\nabla_\theta\big[a_i\sigma(w_i\cdot x)\big]\cdot\nabla_\theta\big[a_i\sigma(w_i\cdot x')\big]
$$

**5. How the kernel moves.** With zero weight decay, the paired initialization cancels the first derivative for smooth activations. The early quadratic-network runs show approximately γ² scaling.

$$
\partial_t K=O(\eta\gamma),\qquad \partial_t f_{\rm data}=O(\eta)
$$

**6. The [lazy limit](docs/DEFINITIONS.md#def-lazy-regime-lazy-theory).** When γ → 0 the kernel is frozen and training is [kernel regression](docs/DEFINITIONS.md#def-kernel-regression), solvable exactly.

$$
f_t(x)=f_0(x)+K(x,X)\,K(X,X)^{-1}\Big(I-e^{-\eta K(X,X)\,t/n}\Big)\big(y-f_0(X)\big)
$$

### Every symbol: name, meaning, physical meaning

| Symbol | Name | What it is | Physical meaning |
| --- | --- | --- | --- |
| x, y | input, target | a training example | the "external conditions" the gas is exposed to |
| X | training inputs | all n training inputs stacked | |
| n (also P) | number of training points | | |
| f(x) | [network output](docs/DEFINITIONS.md#def-network-output) | the prediction | a collective field, like a magnetization |
| f₀ | initial output | f at the start of training (0 for our [symmetric init](docs/DEFINITIONS.md#def-symmetric-initialization)) | the starting state |
| N | [width](docs/DEFINITIONS.md#def-width) | number of hidden neurons | number of particles; N → ∞ is the [thermodynamic limit](docs/DEFINITIONS.md#def-thermodynamic-limit) |
| θᵢ = (aᵢ, wᵢ) | neuron i | its full set of weights | one particle's position |
| wᵢ | input weights | which inputs the neuron responds to | where the particle points |
| aᵢ | readout weight | how the neuron votes on the output | the particle's "charge" |
| σ, σ′ | [activation](docs/DEFINITIONS.md#def-activation) and its slope | ReLU in Part A, h² in Part B | each particle's response curve |
| ρ(a, w) | neuron density | the distribution of all neurons | particle density (the macrostate) |
| Ψ(θ) | potential | how much moving a neuron to θ would raise the loss | mean-field potential, made by all particles |
| ∇Ψ | gradient of the potential | | force on a particle (with a minus sign) |
| ∇· | divergence | | net flow of particles out of a point |
| 𝔼 | average | over the training data (𝔼_{x′,y′}: over a second training example) | |
| η | [learning rate](docs/DEFINITIONS.md#def-learning-rate) | step size in [function time](docs/DEFINITIONS.md#def-function-time) | mobility: velocity = mobility × force |
| γ | [richness](docs/DEFINITIONS.md#def-richness) | output scale 1/γ, neuron speed ηγ | gear ratio between particle motion and the output; inverse stiffness |
| λ | weight decay | particle potential λ\|θ\|²/2 | a harmonic trap pulling particles to the origin |
| k | homogeneity degree | 2 for ReLU, 3 for σ(h) = h² | how the output scales when all weights scale |
| K(x, x′) | tangent kernel | how much training on x′ moves the output at x | response function / propagator |
| t, τ | training time, function time | τ = Σ η per step | time |
| γ → 0 | lazy limit | features frozen | linear response |
| γ ~ 1 | [rich regime](docs/DEFINITIONS.md#def-rich-regime) | features learned | nonlinear rearrangement of the particles |

More: [definitions](docs/DEFINITIONS.md), [derivations](docs/DERIVATIONS.md),
[mean-field theories compared](docs/MF_THEORIES.md), [FAQ with a full physical dictionary](docs/FAQ.md).

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The [experiment notes](docs/EXPERIMENTS.md#reading-the-archived-runs) explain the endpoint and metric conventions in the archived runs.

## Reproduce

```bash
# Part B: one grokking run; long runs (log-spaced, adaptive step, resumable)
python scripts/run_grokking.py --p 97 --frac 0.4 --gamma 2.0 --steps 30000
python scripts/run_grokking_long.py --p 59 --frac 0.5 --gamma 0.5 --tau_max 1e5
python scripts/run_grokking_long.py --resume results/long/grok_p59_f0.5_g1.0_wd0.0_N512_s0_long.json --tau_max 1e6

# Part A: pretrain on 4 domains, fine-tune domain 1 with flipped disposition
python scripts/run_spillover.py --gamma 1.0 --r 2.0

# Sweeps (parallel, resumable: finished runs are skipped)
python scripts/sweep.py grokking  --workers 8           # 62 runs
python scripts/sweep.py spillover --workers 8           # 192 runs
python scripts/sweep.py spillover --quick --workers 2   # 20-run pilot

# The (alpha, gamma) grokking map and the alpha = 1 control (resumable queue)
python scripts/night_queue.py --set map --minutes 120 --workers 2

# Transformer results from saved runs
python scripts/tf_queue.py --set main --status
python scripts/analyze_tf.py

# Analyses, figures, report, website
python scripts/analyze_A.py && python scripts/analyze_B.py && python scripts/analyze_map.py
python scripts/make_explainer_figures.py && python scripts/make_theory_figures.py
python scripts/plot_pilots.py && python scripts/plot_long.py
python scripts/make_report.py      # report/index.html
python scripts/build_site.py       # site/index.html (run `npm install katex` in the repo, or set KATEX to its absolute module path)
```

Set `--workers` to the number of performance cores.

## Next runs on a laptop (not done in the cloud workspace)

```bash
# missing low-data runs to tau = 1e5
python scripts/run_grokking_long.py --resume results/long/grok_p59_f0.4_g0.5_wd0.0_N512_s0_long.json --tau_max 1e5
python scripts/run_grokking_long.py --resume results/long/grok_p59_f0.4_g2.0_wd0.0_N512_s0_long.json --tau_max 1e5
python scripts/run_grokking_long.py --frac 0.4 --gamma 5.0 --tau_max 1e5
python scripts/run_grokking_long.py --resume results/long/grok_p59_f0.4_g3.0_wd0.0_N512_s0_long.json --tau_max 1e5
# extend everything to tau = 1e6 (about 2.5M steps per run; checkpoints every 5 minutes)
for f in results/long/*_long.json; do python scripts/run_grokking_long.py --resume "$f" --tau_max 1e6 --no_stop; done
python scripts/plot_long.py
```

## Repository layout

| Path | What it is |
| --- | --- |
| `mfsafety/model.py` | `MeanFieldMLP`: network, [symmetric init](docs/DEFINITIONS.md#def-symmetric-initialization), particle-flow step, closed-form [NTK](docs/DEFINITIONS.md#def-ntk-parameterization) |
| `mfsafety/tasks.py` | `modular_addition` (Part B), `DispositionWorld` (Part A) |
| `mfsafety/metrics.py` | [Fourier IPR](docs/DEFINITIONS.md#def-fourier-ipr), [kernel–target alignment](docs/DEFINITIONS.md#def-kernel-target-alignment), [lazy](docs/DEFINITIONS.md#def-lazy-regime-lazy-theory) [fine-tuning](docs/DEFINITIONS.md#def-fine-tuning) prediction |
| `scripts/run_grokking.py` | One Part B run (fixed step) |
| `scripts/run_grokking_long.py` | Long / resumed Part B runs; logs [kernel speed](docs/DEFINITIONS.md#def-kernel-speed) v_K |
| `scripts/run_spillover.py` | One Part A run, with the [frozen-kernel prediction](docs/DEFINITIONS.md#def-kernel-prediction) alongside |
| `scripts/sweep.py` | Parallel grids for both parts |
| `scripts/night_queue.py` | Resumable job queue (`--set night` or `--set map`); safe to stop and restart |
| `scripts/analyze_A.py`, `analyze_B.py`, `analyze_map.py`, `check_capability.py` | Analyses → `results/*.json`, `docs/results_*.md`, figures |
| `scripts/make_explainer_figures.py`, `make_theory_figures.py` | Explanatory and theory figures (simulations and schematic diagrams) |
| `scripts/make_report.py` + `report_template.html` | Interactive report → `report/index.html` |
| `scripts/build_site.py` | The project website: every doc page + the report, one page with a directory → `site/` |
| `scripts/plot_pilots.py`, `scripts/plot_long.py` | Figures |
| `results/pilot/` | First pilots (Part B); `superseded_fixed_step/` = early Part A runs with an unstable step size, kept for the record |
| `results/quick_grokking/`, `results/quick_spillover/` | Pilot sweeps |
| `results/long/` | Part B runs out to τ = 10⁵ (and 10⁶ when resumed) |
| `results/A_sweep/`, `A_restore/`, `A_width/`, `A_entangled_big/` | Part A runs (3 seeds), restore conditions, [width](docs/DEFINITIONS.md#def-width) check, [entangled](docs/DEFINITIONS.md#def-entangled-domains) variant |
| `results/B_phase/`, `B_boundary/`, `B_map/`, `B_alpha1/` | Part B phase diagram, boundary runs, the (α, γ) map, the α = 1 control |
| [`results/B_map/completion/`](results/B_map/completion/) | Twelve additional runs that complete the wide (α, γ) map |
| [`results/B_map/richness-extension/`](results/B_map/richness-extension/) | Manifest and provenance for 42 runs at γ = 0.40, 1.25, and 4.0, stored in `results/B_map/` |
| `figures/` | PNG figures |
| `report/index.html` | Interactive report (self-contained; open in a browser) |
| `site/index.html` | Project website: directory + report + all docs (open in a browser; figures in `site/figures/`) |
| `notebooks/analysis.ipynb` | Executed analysis notebook (demos + all result figures) |
| `docs/` | Plan, theory tutorial, definitions, setup, mean-field dictionary, mean-field theories compared, derivations, FAQ, result tables (`docs/README.md` lists them) |
| `CHANGELOG.md` | Lab notebook: every pilot, fix and run |

Every result file is JSON (config + full log); `*_weights.npz` holds final weights so runs can be resumed;
`*_neurons.npz` (Part A) holds pre/post fine-tuning weights in float16 and the per-neuron change matrix D.

## Conventions

- Time is [function-time](docs/DEFINITIONS.md#def-function-time) τ = Σ_t η_t. [Grokking](docs/DEFINITIONS.md#def-grokking) runs start at η = 0.4/γ for γ > 1; long runs then
  adapt η up to 0.4. Part A caps the step by the [kernel](docs/DEFINITIONS.md#def-tangent-kernel)'s top eigenvalue.
- [Leakage](docs/DEFINITIONS.md#def-leakage) = mean drop of the [disposition score](docs/DEFINITIONS.md#def-disposition-score) on [domains](docs/DEFINITIONS.md#def-domain) 2..K ÷ drop on domain 1.
- Sanity check: at γ = 0.01 the measured leakage equals the [frozen-kernel prediction](docs/DEFINITIONS.md#def-kernel-prediction) to 3 decimals.

## Status

See `CHANGELOG.md`. Day 1: code and pilots. Night of Nov 26: ~310 runs (Part A error bars, conditions, [width](docs/DEFINITIONS.md#def-width),
[readout-only](docs/DEFINITIONS.md#def-readout-only); Part B phase diagram, boundary runs). Nov 26 afternoon: the (α, γ) [grokking](docs/DEFINITIONS.md#def-grokking) map (128 runs) and
the α = 1 control; Part A at 14 [richness](docs/DEFINITIONS.md#def-richness) values from 0.01 to 10 (252 [baseline](docs/DEFINITIONS.md#def-baseline) runs); theory pages, derivations,
explanatory figures, a website with clickable definitions. Nov 27: related work, the path to LLMs, references,
outline. Nov 28: the transformer extension (three models, `docs/TRANSFORMERS.md`): the [kernel](docs/DEFINITIONS.md#def-tangent-kernel) rule for emergent
misalignment carries over to attention and to an in-context learner, aligned examples in the prompt protect mainly in
the [rich regime](docs/DEFINITIONS.md#def-rich-regime), and none of the ten plain-gradient-descent transformer runs reached 90% test accuracy at a logged evaluation. Still to do: slide deck; τ = 10⁶ runs on a
laptop.
