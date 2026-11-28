# Docs

| File | Contents |
| --- | --- |
| `PLAN.md` | Goal, research question, status and next steps, original timeline, references |
| `THEORY.md` | Mean-field theory with γ explicit: frameworks, Wasserstein gradient flow, code ↔ equations, equation review, NTK parameterization, kernel speed |
| `EXPERIMENTS.md` | Models (Gromov's modular addition; the disposition world), sweeps, results so far, novelty |
| `DEFINITIONS.md` | Every term in one table: symbol, meaning, range, what 0 and 1 mean |
| `SETUP.md` | Both experiments, every parameter, pictures of the setup, what γ is |
| `MEAN_FIELD.md` | Mean-field dictionary: Hamiltonian, dimension, equation of motion, fixed points, RG, flow diagram |
| `MF_THEORIES.md` | Mean-field theories compared: Curie–Weiss, signal propagation, Bayesian/NNGP, kernel renormalization, NTK, Wasserstein flow, μP, DMFT, Langevin, replica |
| `DERIVATIONS.md` | Step-by-step derivations D1–D13 with γ explicit and the code line for each step |
| `FAQ.md` | Answers to every question, plus a physical dictionary of all quantities |
| `RELATED_WORK.md` | Related papers (closest, emergent misalignment, grokking, the method, 2025–26 papers) and the history of the Wasserstein flow |
| `EM_AND_LLMS.md` | How Part A maps onto emergent misalignment in LLMs, and the proposed LLM experiment |
| `OUTLINE.md` | The project as a report outline (sections and subsections), status, potential next steps |
| `REFERENCES.md` | Every reference cited in the project, numbered and grouped by topic |
| `TRANSFORMERS.md` | The transformer extension: Option 1 (heads as particles), Option 3 (tiny transformer), Option 2 (in-context) |
| `results_A.md`, `results_B.md`, `results_map.md` | Auto-generated result tables |

The same pages are rendered as one website with a directory (`site/index.html`, built by `scripts/build_site.py`), and
the living versions (editable, with comments) are in the project's Claude doc.

## Question log

| # | Question | Where |
| --- | --- | --- |
| 1 | Which mean-field theory should we choose? | THEORY §1 |
| 2 | What is a Wasserstein gradient flow? | THEORY §2 |
| 3 | What grokking sweep should we do? | EXPERIMENTS, Part B |
| 4 | What model should we consider? | EXPERIMENTS |
| 5 | What does it mean for the disposition to be its own output head? | EXPERIMENTS, Part A |
| 6 | What do "one number" and "two numbers" mean; what do the functions do? | EXPERIMENTS, Part A |
| 7 | What does Gromov's model do, and why use it? | EXPERIMENTS, Part B |
| 8 | What exactly is fine-tuned; why this input and target? | EXPERIMENTS, Part A |
| 9 | Is any of this new? | EXPERIMENTS, What is new |
| 10 | Can we speed-run it in a week; what runs first? | PLAN, Timeline |
| 11 | What happens at γ = 1, 2, 3? | EXPERIMENTS, Part B |
| 12 | All mean-field equations and definitions with γ explicit | THEORY §3b |
| 13 | Why only γ = 1, 2, 3? | PLAN, Timeline notes |
| 14 | Extend the grokking plots to τ = 10⁵ and 10⁶ | EXPERIMENTS, Part B; `figures/grokking_long.png` |
| 15 | What is the NTK parameterization; what is the speed of the kernel? | THEORY §3b (end) |
| 16 | Find the minimum γ for each α; slider over α and γ | `results_map.md`; interactive report (map) |
| 17 | What is α? What about α = 0 and α = 1? | FAQ; `results_map.md` (α = 1 control) |
| 18 | All definitions; the setup with every parameter; pictures of the setup | DEFINITIONS, SETUP |
| 19 | What is γ, better explained? | SETUP; FAQ Part 2 (γ physically) |
| 20 | How is everything related to mean-field theory: Hamiltonian, dimension, equation of motion, fixed points, RG, flow diagram | MEAN_FIELD |
| 21 | Under each report diagram: what each parameter means, what 0 and 1 mean, what to notice; what is the Fourier IPR | report captions; FAQ |
| 22 | Why two layers; what more layers would change; richness; frozen kernel; lazy theory; leakage; domain distance; baseline vs weight decay | FAQ Part 1 |
| 23 | What is the disposition direction; narrow fine-tuning; the lazy (kernel) limit; the kernel; spillover by kernel overlap | FAQ Part 2; DERIVATIONS D7–D8 |
| 24 | Why modular addition? | FAQ Part 2 |
| 25 | More derivations | DERIVATIONS |
| 26 | Which mean-field theory; DMFT; Bayesian mean field; other mean-field theories with equations, figures and a comparison table; which builds on which | MF_THEORIES |
| 27 | What is the μP way; what is ρ(a, w); what is a Wasserstein gradient flow and how did we use it; what is the NTK limit | FAQ Part 2; MF_THEORIES §8–10 |
| 28 | Every quantity as a physical concept; the project as a physical picture | FAQ Part 2 (table and story) |
| 29 | What are knots; what is a domain and the separation between domains; what is γ physically | FAQ Part 2 |
| 30 | One artifact with many pages and a directory | `site/` (published as the project website) |
| 31 | Which models and neural networks did we use to test? | SETUP (The networks we tested); FAQ Part 3 |
| 32 | Is it called the Wasserstein gradient flow? Summarize what we have been doing | FAQ Part 3 |
| 33 | Which papers are related? Which recent papers? | RELATED_WORK |
| 34 | How is it related to emergent misalignment? | EM_AND_LLMS; FAQ Part 3 |
| 35 | How would the runs go to emergent misalignment in LLMs instead of grokking in a toy network? | EM_AND_LLMS |
| 36 | What is the gradient flow called and where is it from? | FAQ Part 3; RELATED_WORK (history) |
| 37 | What kind of mean-field theory: spins up/down? 2-D? continuous or discrete? | FAQ Part 3 |
| 38 | What are the current steps and the outline of the next steps? | PLAN (Status and next steps) |
| 39 | Which transformer examples are also mean-field theories? | TRANSFORMERS; REFERENCES §5 |
| 40 | Test a small transformer on the same questions (Options 1, 3, then 2) | TRANSFORMERS |
| 41 | Gather all references; an outline with sections, subsections and next steps | REFERENCES; OUTLINE |
