# Related work

**Short answer.** The project sits where three lines of work meet: the mean-field (Wasserstein-flow) theory of wide
networks, [grokking](DEFINITIONS.md#def-grokking) as a lazy-to-rich [phase transition](DEFINITIONS.md#def-phase-transition), and [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) in language models. The four
papers closest to what we did are listed first. Links were checked during the project; entries without a link are
cited from memory.

## Closest to what we did

| Paper | What it does | How it relates |
| --- | --- | --- |
| [Lauditi, Bordelon, Pehlevan (ICLR 2026), Transfer Learning in Infinite Width Feature Learning Networks](https://arxiv.org/abs/2507.04448) | [Mean-field theory](DEFINITIONS.md#def-mean-field-theory) of pretraining then [fine-tuning](DEFINITIONS.md#def-fine-tuning), with a [richness](DEFINITIONS.md#def-richness) dial | Nearest relative of Part A |
| [Kumar, Bordelon, Gershman, Pehlevan (ICLR 2024), Grokking as the Transition from Lazy to Rich Training Dynamics](https://arxiv.org/abs/2310.06110) | [Grokking](DEFINITIONS.md#def-grokking) controlled by the same γ | Nearest relative of Part B |
| [Li, Dai, Wang, Tan (2026), Emergent Misalignment Is Not Magical](https://arxiv.org/abs/2608.29118) | Base-model [representational distance](DEFINITIONS.md#def-representational-distance) predicts [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) (Spearman −0.73 over 12 settings) | Our lazy-limit result is its exact toy version |
| [Rubin, Seroussi, Ringel (ICLR 2024), Grokking as a First Order Phase Transition in Two Layer Networks](https://arxiv.org/abs/2310.03789) | Grokking as a first-order transition in an adaptive-kernel theory | How we read the [grokking boundary](DEFINITIONS.md#def-grokking-boundary) |

## Emergent misalignment

- [Betley et al. (Nature 2026), Training large language models on narrow tasks can lead to broad misalignment](https://www.researchgate.net/publication/399777183_Training_large_language_models_on_narrow_tasks_can_lead_to_broad_misalignment): the original phenomenon ([fine-tuning](DEFINITIONS.md#def-fine-tuning) on insecure code only).
- [Turner, Soligo, Taylor, Rajamanoharan, Nanda (2025), Model Organisms for Emergent Misalignment](https://arxiv.org/abs/2506.11613): [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) in open models as small as 0.5B parameters, with a single rank-1 LoRA adapter; open datasets (bad medical advice, risky financial advice, extreme sports); a [phase transition](DEFINITIONS.md#def-phase-transition) during fine-tuning. The starting point for an LLM version of Part A.
- [Soligo, Turner, Rajamanoharan, Nanda (ICLR 2026), Emergent Misalignment is Easy, Narrow Misalignment is Hard](https://arxiv.org/abs/2602.07852): the broad misaligned solution has lower norm and is more stable than the [narrow](DEFINITIONS.md#def-narrow-fine-tuning) one.
- [Soligo et al. (2025), Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/abs/2506.11618) and [Wang et al. (2025), Persona Features Control Emergent Misalignment](https://arxiv.org/abs/2506.19823): one shared "misalignment direction", the inspiration for our [disposition](DEFINITIONS.md#def-disposition) feature.
- [Understanding Emergent Misalignment via Feature Superposition Geometry (2026)](https://arxiv.org/abs/2605.00842).
- Malladi et al. (ICML 2023), A Kernel-Based View of Language Model Fine-Tuning, arXiv:2210.05643: LLM fine-tuning is often well described by a [frozen kernel](DEFINITIONS.md#def-frozen-kernel); the basis for testing our [kernel](DEFINITIONS.md#def-tangent-kernel) predictor in LLMs.

## Grokking

- Power et al. (2022), [Grokking](DEFINITIONS.md#def-grokking): [Generalization](DEFINITIONS.md#def-generalization) Beyond Overfitting on Small Algorithmic Datasets, arXiv:2201.02177: the original observation.
- [Gromov (2023), Grokking Modular Arithmetic](https://arxiv.org/abs/2301.02679): the exact model and Fourier solution we use.
- [Nanda, Chan, Lieberum, Smith, Steinhardt (ICLR 2023), Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217): Fourier progress measures, the idea behind our [IPR](DEFINITIONS.md#def-fourier-ipr) [order parameter](DEFINITIONS.md#def-order-parameter).
- Xu (2026), [Early-warning](DEFINITIONS.md#def-early-warning) signals of grokking via loss-landscape geometry, arXiv:2602.16967: another early-warning approach to compare with ours.

## Mean-field theory of neural networks (the method)

- [Mei, Montanari, Nguyen (2018)](https://arxiv.org/abs/1804.06561), [Chizat, Bach (2018)](https://arxiv.org/abs/1805.09545), [Rotskoff, Vanden-Eijnden (2018)](https://arxiv.org/abs/1805.00915), Sirignano, Spiliopoulos (2018): two-layer networks as a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of their [neurons](DEFINITIONS.md#def-neuron).
- [Mei, Misiakiewicz, Montanari (2019)](https://arxiv.org/abs/1902.06015): dimension-free bounds, the [kernel](DEFINITIONS.md#def-tangent-kernel) limit, and noisy (Langevin) training.
- [Chizat, Oyallon, Bach (2019), On Lazy Training](https://arxiv.org/abs/1812.07956): [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) versus [rich](DEFINITIONS.md#def-rich-regime), where our γ comes from.
- Jacot, Gabriel, Hongler (2018), Neural Tangent Kernel, arXiv:1806.07572: the lazy limit.
- [Yang, Hu (2021), Tensor Programs IV](https://arxiv.org/abs/2011.14522): [μP](DEFINITIONS.md#def-mup) scaling.
- [Bordelon, Pehlevan (2022), Self-Consistent Dynamical Field Theory of Kernel Evolution](https://arxiv.org/abs/2205.09653) and their [2026 DMFT review](https://arxiv.org/abs/2601.01010): [DMFT](DEFINITIONS.md#def-dmft) for deep networks; our flow is its two-layer case.
- [Bordelon, Chaudhry, Pehlevan, Infinite Limits of Multi-head Transformer Dynamics](https://arxiv.org/abs/2405.15712).
- [Bayesian mean field](DEFINITIONS.md#def-bayesian-mean-field): [Seroussi, Naveh, Ringel (2023)](https://arxiv.org/abs/2112.15383), [Li, Sompolinsky (2021)](https://arxiv.org/abs/2012.04030), [Pacelli et al. (2023)](https://arxiv.org/abs/2209.04882).
- [Sompolinsky, Crisanti, Sommers (1988), Chaos in Random Neural Networks](https://doi.org/10.1103/PhysRevLett.61.259): where DMFT for neural networks began.

## Recent papers on Wasserstein flows of networks (late 2025 – 2026)

| Paper | Why it matters here |
| --- | --- |
| [Göring, Mingard, Nam, Louis (Oct 2025), A simple mean field model of feature learning](https://arxiv.org/abs/2510.15174) | [Mean-field theory](DEFINITIONS.md#def-mean-field-theory) of two-layer networks under Langevin training with a sharp feature-learning onset: the equilibrium cousin of our lazy-to-rich dial |
| [Global convergence of gradient flow for wide shallow models beyond homogeneous nonlinearities (May 2026)](https://arxiv.org/abs/2605.10775) | Extends Chizat–Bach global convergence to more [activations](DEFINITIONS.md#def-activation) |
| [Quantitative Convergence of Wasserstein Gradient Flows of Kernel Mean Discrepancies (Mar 2026)](https://arxiv.org/abs/2603.01977) | Convergence rates for the flow, including shallow networks at infinite [width](DEFINITIONS.md#def-width) |
| [Acciaio, Heiss, Pammer, Yan (Mar 2026), Implicit Regularization of Large Neural Networks via Mean-Field Formulation](https://arxiv.org/abs/2603.20892) | Early stopping as a Wasserstein-type regularizer |
| [Mean-field analysis of normalized steepest descent (ICML 2026)](https://icml.cc/virtual/2026/72292) | The same framework for the normalized optimizers now used for LLMs |
| [Optimal Transport for Machine Learners (2025 lecture notes)](https://arxiv.org/abs/2505.06589) | Section 15.4 derives "training a two-layer network = [Wasserstein flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of its [neurons](DEFINITIONS.md#def-neuron)" |

## Transformers as particles (toward LLMs; our parked Part C)

- [Barboni, de Hoop, Furuya, Peyré (May 2026), Training Infinitely Deep and Wide Transformers](https://arxiv.org/abs/2605.17660): [mean-field theory](DEFINITIONS.md#def-mean-field-theory) of *training* transformers as depth and heads → ∞; the framework an LLM version of Part A would need.
- [Rigollet (Dec 2025), The Mean-Field Dynamics of Transformers](https://arxiv.org/abs/2512.01868): tokens as interacting particles; clustering, metastability, saddle-to-saddle motion.
- [Massucco, Del Grande, Carioni (May 2026), Multi-Headed Transformer Architectures as Time-dependent Wasserstein Gradient Flows](https://arxiv.org/abs/2605.18870).
- [Geshkovski, Letrouit, Polyanskiy, Rigollet, A Mathematical Perspective on Transformers](https://arxiv.org/abs/2312.10794).

## Where the Wasserstein gradient flow comes from

| Year | Who | What |
| --- | --- | --- |
| 1781 | Monge | Optimal transport: the cheapest way to move a pile of earth into a hole |
| 1938 | Vlasov | Mean-field equation for a plasma: particles moving in a field they create together |
| 1942 | Kantorovich | The modern form of the transport problem |
| 1966 | McKean | The probability version of Vlasov's equation (McKean–Vlasov) |
| 1969–70 | Vaserstein; Dobrushin | The transport distance used for Markov processes; Dobrushin named it the "Vasershtein distance" |
| 1998 | Jordan, Kinderlehrer, Otto | Diffusion is gradient descent of a free energy in this distance (the [JKO](DEFINITIONS.md#def-jko-step) scheme) |
| 2001 | Otto | "Otto calculus": the space of distributions as a curved manifold |
| 2005 | Ambrosio, Gigli, Savaré | The rigorous theory: *Gradient Flows in Metric Spaces and in the Space of Probability Measures* |
| 2018 | Mei–Montanari–Nguyen; Chizat–Bach; Rotskoff–Vanden-Eijnden; Sirignano–Spiliopoulos | Training a wide two-layer network is a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) of its [neurons](DEFINITIONS.md#def-neuron) |

The novelty check (has anyone already run our two experiments?) is still to do.
