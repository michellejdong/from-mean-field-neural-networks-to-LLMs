# References

Every work cited anywhere in the project, in one list, grouped by topic. "Used for" says where it enters the project.
Links were opened and checked during the project; entries without a link are cited from memory.

## 1. Emergent misalignment and AI safety

| # | Reference | Used for |
| --- | --- | --- |
| 1 | [Betley et al. (Nature 2026), Training large language models on narrow tasks can lead to broad misalignment](https://www.researchgate.net/publication/399777183_Training_large_language_models_on_narrow_tasks_can_lead_to_broad_misalignment) | The phenomenon Part A models |
| 2 | [Turner, Soligo, Taylor, Rajamanoharan, Nanda (2025), Model Organisms for Emergent Misalignment](https://arxiv.org/abs/2506.11613) | 0.5B models, rank-1 LoRA, open datasets: the LLM test bed |
| 3 | [Soligo, Turner, Rajamanoharan, Nanda (ICLR 2026), Emergent Misalignment is Easy, Narrow Misalignment is Hard](https://arxiv.org/abs/2602.07852) | Broad solution has lower norm; narrow vs general competition |
| 4 | [Soligo, Turner, Rajamanoharan, Nanda (2025), Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/abs/2506.11618) | A shared misalignment direction: our disposition feature |
| 5 | [Wang et al. (2025), Persona Features Control Emergent Misalignment](https://arxiv.org/abs/2506.19823) | The same idea, via persona features |
| 6 | [Li, Dai, Wang, Tan (2026), Emergent Misalignment Is Not Magical](https://arxiv.org/abs/2608.29118) | Representational distance predicts emergent misalignment (Spearman −0.73) |
| 7 | [Understanding Emergent Misalignment via Feature Superposition Geometry (2026)](https://arxiv.org/abs/2605.00842) | Related mechanism |
| 8 | Malladi et al. (ICML 2023), A Kernel-Based View of Language Model Fine-Tuning, arXiv:2210.05643 | LLM fine-tuning as a frozen kernel: basis for the LLM kernel test |

## 2. Grokking

| # | Reference | Used for |
| --- | --- | --- |
| 9 | Power et al. (2022), Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets, arXiv:2201.02177 | The original observation |
| 10 | [Gromov (2023), Grokking Modular Arithmetic](https://arxiv.org/abs/2301.02679) | The Part B model and its Fourier solution |
| 11 | [Nanda, Chan, Lieberum, Smith, Steinhardt (ICLR 2023), Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) | Fourier progress measures; the one-layer transformer (Option 3) |
| 12 | [Kumar, Bordelon, Gershman, Pehlevan (ICLR 2024), Grokking as the Transition from Lazy to Rich Training Dynamics](https://arxiv.org/abs/2310.06110) | Grokking controlled by γ |
| 13 | [Rubin, Seroussi, Ringel (ICLR 2024), Grokking as a First Order Phase Transition in Two Layer Networks](https://arxiv.org/abs/2310.03789) | Phase-transition reading of the boundary |
| 14 | Xu (2026), Early-warning signals of grokking via loss-landscape geometry, arXiv:2602.16967 | Another early-warning method |

## 3. Mean-field theory of neural networks

| # | Reference | Used for |
| --- | --- | --- |
| 15 | [Mei, Montanari, Nguyen (PNAS 2018), A Mean Field View of the Landscape of Two-Layer Neural Networks](https://arxiv.org/abs/1804.06561) | The Wasserstein-flow framework we simulate |
| 16 | [Chizat, Bach (NeurIPS 2018), On the Global Convergence of Gradient Descent for Over-parameterized Models using Optimal Transport](https://arxiv.org/abs/1805.09545) | Same; global convergence |
| 17 | [Rotskoff, Vanden-Eijnden (2018), Trainability and Accuracy of Neural Networks: An Interacting Particle System Approach](https://arxiv.org/abs/1805.00915) | Same; particle-system view |
| 18 | Sirignano, Spiliopoulos (2018), Mean Field Analysis of Neural Networks: A Law of Large Numbers, arXiv:1808.09372 | Same |
| 19 | [Mei, Misiakiewicz, Montanari (COLT 2019), Mean-field theory of two-layers neural networks: dimension-free bounds and kernel limit](https://arxiv.org/abs/1902.06015) | Kernel limit; noisy training |
| 20 | [Chizat, Oyallon, Bach (NeurIPS 2019), On Lazy Training in Differentiable Programming](https://arxiv.org/abs/1812.07956) | Lazy vs rich: the origin of γ |
| 21 | Jacot, Gabriel, Hongler (NeurIPS 2018), Neural Tangent Kernel, arXiv:1806.07572 | The lazy (NTK) limit |
| 22 | [Yang, Hu (ICML 2021), Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks](https://arxiv.org/abs/2011.14522) | μP scaling |
| 23 | Yang et al. (2022), Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer, arXiv:2203.03466 | μP for transformers (Option 3) |
| 24 | [Bordelon, Pehlevan (NeurIPS 2022), Self-Consistent Dynamical Field Theory of Kernel Evolution in Wide Neural Networks](https://arxiv.org/abs/2205.09653) | DMFT for deep networks |
| 25 | [Bordelon, Pehlevan (2026), Disordered Dynamics in High Dimensions (DMFT review)](https://arxiv.org/abs/2601.01010) | DMFT background |
| 26 | [Lauditi, Bordelon, Pehlevan (ICLR 2026), Transfer Learning in Infinite Width Feature Learning Networks](https://arxiv.org/abs/2507.04448) | Nearest relative of Part A |
| 27 | [Seroussi, Naveh, Ringel (Nat. Commun. 2023), Separation of Scales and a Thermodynamic Description of Feature Learning in Some CNNs](https://arxiv.org/abs/2112.15383) | Adaptive kernels (Bayesian mean field) |
| 28 | [Li, Sompolinsky (PRX 2021), Statistical Mechanics of Deep Linear Neural Networks: The Back-propagating Kernel Renormalization](https://arxiv.org/abs/2012.04030) | Kernel renormalization |
| 29 | [Pacelli et al. (Nat. Mach. Intell. 2023), A Statistical Mechanics Framework for Bayesian Deep Neural Networks Beyond the Infinite-Width Limit](https://arxiv.org/abs/2209.04882) | Kernel renormalization at P ∝ N |
| 30 | Chizat (2022), Mean-Field Langevin Dynamics: Exponential Convergence and Annealing, arXiv:2202.01009 | Mean-field Langevin |
| 31 | Neal (1996), Bayesian Learning for Neural Networks (Springer) | Infinite Bayesian networks = Gaussian processes |
| 32 | Lee et al. (ICLR 2018), Deep Neural Networks as Gaussian Processes, arXiv:1711.00165 | NNGP |
| 33 | Matthews et al. (ICLR 2018), Gaussian Process Behaviour in Wide Deep Neural Networks, arXiv:1804.11271 | NNGP |
| 34 | Poole et al. (NeurIPS 2016), Exponential Expressivity in Deep Neural Networks through Transient Chaos, arXiv:1606.05340 | Signal propagation, edge of chaos |
| 35 | Schoenholz et al. (ICLR 2017), Deep Information Propagation, arXiv:1611.01232 | Signal propagation |

## 4. Recent papers on Wasserstein flows of networks (2025–2026)

| # | Reference | Used for |
| --- | --- | --- |
| 36 | [Göring, Mingard, Nam, Louis (2025), A Simple Mean Field Model of Feature Learning](https://arxiv.org/abs/2510.15174) | Equilibrium cousin of the lazy-to-rich dial |
| 37 | [On the Global Convergence of Gradient Flow for Wide Shallow Models beyond Homogeneous Nonlinearities (2026)](https://arxiv.org/abs/2605.10775) | Global convergence for more activations |
| 38 | [Quantitative Convergence of Wasserstein Gradient Flows of Kernel Mean Discrepancies (2026)](https://arxiv.org/abs/2603.01977) | Convergence rates |
| 39 | [Acciaio, Heiss, Pammer, Yan (2026), Implicit Regularization of Large Neural Networks via Mean-Field Formulation](https://arxiv.org/abs/2603.20892) | Early stopping as a Wasserstein-type regularizer |
| 40 | [On the Mean-field Analysis of Normalized Steepest Descent via Linear Minimization Oracles (ICML 2026)](https://icml.cc/virtual/2026/72292) | Normalized optimizers in the same framework |
| 41 | [Optimal Transport for Machine Learners (2025 lecture notes)](https://arxiv.org/abs/2505.06589) | Textbook derivation of two-layer training as a Wasserstein flow |

## 5. Transformers and mean-field theory

| # | Reference | Used for |
| --- | --- | --- |
| 42 | [Bordelon, Chaudhry, Pehlevan (NeurIPS 2024), Infinite Limits of Multi-head Transformer Dynamics](https://arxiv.org/abs/2405.15712) | Heads as particles (H → ∞): Option 1 |
| 43 | [Gao, Cao, Li, He, Wang, Liu, Klusowski, Fan (NeurIPS 2024), Global Convergence in Training Large-Scale Transformers](https://arxiv.org/abs/2410.23610) | Transformer training as a Wasserstein flow |
| 44 | [Barboni, de Hoop, Furuya, Peyré (2026), Training Infinitely Deep and Wide Transformers](https://arxiv.org/abs/2605.17660) | Heads → ∞ and depth → ∞ |
| 45 | [Kim, Suzuki (ICML 2024), Transformers Learn Nonlinear Features In Context: Nonconvex Mean-field Dynamics on the Attention Landscape](https://arxiv.org/abs/2402.01258) | MLP particles + linear attention: Option 2 |
| 46 | [Rigollet (2025), The Mean-Field Dynamics of Transformers](https://arxiv.org/abs/2512.01868) | Tokens as particles (Part C) |
| 47 | [Massucco, Del Grande, Carioni (2026), Multi-Headed Transformer Architectures as Time-dependent Wasserstein Gradient Flows](https://arxiv.org/abs/2605.18870) | Tokens as particles |
| 48 | [Geshkovski, Letrouit, Polyanskiy, Rigollet, A Mathematical Perspective on Transformers](https://arxiv.org/abs/2312.10794) | Tokens as particles (Part C) |

## 6. Statistical physics background

| # | Reference | Used for |
| --- | --- | --- |
| 49 | Weiss (1907), L'hypothèse du champ moléculaire et la propriété ferromagnétique | The first mean-field theory |
| 50 | Sherrington, Kirkpatrick (1975), Solvable Model of a Spin-Glass, PRL 35, 1792 | Spin glasses |
| 51 | Thouless, Anderson, Palmer (1977), Solution of "Solvable model of a spin glass", Phil. Mag. 35, 593 | TAP equations |
| 52 | Mézard, Parisi, Virasoro (1987), Spin Glass Theory and Beyond (World Scientific) | Cavity and replica methods |
| 53 | [Sompolinsky, Crisanti, Sommers (PRL 1988), Chaos in Random Neural Networks](https://doi.org/10.1103/PhysRevLett.61.259) | DMFT of random networks; our DMFT figure |
| 54 | Georges, Kotliar (1992), Hubbard model in infinite dimensions, PRB 45, 6479; Georges, Kotliar, Krauth, Rozenberg (1996), RMP 68, 13 | DMFT in condensed matter |
| 55 | Gardner (1988), The space of interactions in neural network models, J. Phys. A 21, 257 | Statistical mechanics of learning |
| 56 | Engel, Van den Broeck (2001), Statistical Mechanics of Learning (Cambridge) | Replica methods for learning |

## 7. Optimal transport and Wasserstein gradient flows

| # | Reference | Used for |
| --- | --- | --- |
| 57 | Monge (1781), Mémoire sur la théorie des déblais et des remblais | Origin of optimal transport |
| 58 | Vlasov (1938), On vibration properties of electron gas | Mean-field particle equation |
| 59 | Kantorovich (1942), On the translocation of masses | Modern transport problem |
| 60 | McKean (1966), A class of Markov processes associated with nonlinear parabolic equations, PNAS 56, 1907 | McKean–Vlasov equation |
| 61 | Vaserstein (1969), Markov processes over denumerable products of spaces, describing large systems of automata; Dobrushin (1970) | The Wasserstein distance and its name |
| 62 | Jordan, Kinderlehrer, Otto (1998), The variational formulation of the Fokker–Planck equation, SIAM J. Math. Anal. 29, 1 | JKO scheme: diffusion as a Wasserstein gradient flow |
| 63 | Otto (2001), The geometry of dissipative evolution equations: the porous medium equation, Comm. PDE 26, 101 | Otto calculus |
| 64 | Ambrosio, Gigli, Savaré (2005), Gradient Flows in Metric Spaces and in the Space of Probability Measures (Birkhäuser) | Rigorous theory |
