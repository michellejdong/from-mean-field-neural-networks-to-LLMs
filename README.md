# Mean-field theory of grokking and emergent misalignment

[Transformer and Qwen seed checks](reproductions/transformer-qwen-seed-check/README.md) include fresh modulo-23 weight-decay pairs, per-topic capital-city edit measurements, and accuracy checks using the earlier experiments’ saved weights.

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

## Project goals

1. **Measure when generalization arrives.** Use modular addition to follow a network from fitting the training pairs to predicting held-out pairs. Vary the training fraction, richness, modulus, and depth, then record when accuracy, score loss, and Fourier concentration change.
2. **Measure how a narrow fine-tune spreads.** In the disposition world, flip the shared behavioral target on one domain and measure how much the same behavior changes on the other domains. Compare the measurements with the tangent kernel frozen at the pretrained weights.
3. **Check which patterns carry over to attention.** Repeat the questions in small transformer and in-context models. Track capability and disposition separately, and keep the training settings and recorded observation windows with each result. [Experimental setup](docs/EXPERIMENTS.md) · [Transformer models](docs/TRANSFORMERS.md)

## Project outline

| Start here | What you can follow |
| --- | --- |
| [Interactive tutorial](https://michellejdong.github.io/grokking-mean-field-tutorial/) | Start with Outline, work through Content, and use Results to inspect individual training curves. |
| [What does bigger or smaller mean?](https://michellejdong.github.io/grokking-mean-field-tutorial/important-notes/#measure-guide-title) | Look up how to interpret 18 quantities, with examples drawn from the project. |
| [Interactive slides](https://michellejdong.github.io/grokking-mean-field-tutorial/slides/) | Walk through the 30-minute talk, choose the slides you want, and download a copy with your edits. |
| [Offline tutorial](https://github.com/michellejdong/grokking-in-mean-field-tutorial-dec-2026) | Choose **Code → Download ZIP**, extract the six HTML pages together, and open `grokking-mean-field-tutorial.html`. The plots, lookup tables, and slides run locally. |
| [What did longer training change?](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#phase-score-changes) | Compare the saved scores for 2,437 held-out additions and follow the two nearly tied answers to 36 + 28. |
| [How many updates did the same time cutoff take?](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#clock-accepted-updates) | Read the accepted updates and score loss for four richness settings on the same 10-position clock. |
| [Does the modulo-10 result carry over to another seed?](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#clock-seed-examples) | Follow the training curves for three seeds, then choose any of the 60 held-out additions from each split. |
| [Setup](docs/SETUP.md) and [key definitions](#key-definitions) | Read the two tasks, the model, and the measurements before looking at the curves. |
| [Mean-field theory](docs/THEORY.md) and [core equations](#core-equations) | Follow the network, particle flow, tangent kernel, and lazy-limit prediction. |
| [Results at a glance](#results-at-a-glance) | Compare the richness map, prime and composite clocks, depth, spillover, and transformer experiments. |
| [Reproduce](#reproduce) and [experiment archives](#experiment-archives) | Run one example or load the exact logs, weights, and checksums for a study. |
| [Full report outline](docs/OUTLINE.md) and [references](docs/REFERENCES.md) | Follow the longer research argument and its sources. |

## Key definitions

| Term | Meaning in these experiments |
| --- | --- |
| Modulus $p$ | The number of positions on the clock. A run predicts $(a+b)\bmod p$ for ordered pairs $(a,b)$. There are $p^2$ pairs and $p$ possible labels. |
| Training fraction $\alpha$ | The target share of ordered pairs used for fitting. The seeded permutation is split after `round(α × p²)` entries, and the remaining pairs are held out. |
| Paired initialization | In the two-map model, two neurons start with the same input weights and opposite readouts. Their contributions cancel at initialization. The depth pilot preserves the paired readout construction. [Definition](docs/DEFINITIONS.md#def-symmetric-initialization) |
| Richness $\gamma$ | Sets the relative speed of feature movement. In the two-layer model it enters both the readout scale $1/(\gamma N)$ and the particle update. The long trainer also uses it in the initial step-size rule. [Definition](docs/DEFINITIONS.md#def-richness) |
| Function time $\tau$ | The sum of retained step sizes $\eta$. A stability rollback restores both the weights and their clock. With adaptive $\eta$, two runs can reach the same $\tau$ after different numbers of updates. [Definition](docs/DEFINITIONS.md#def-function-time) |
| Accepted and rejected updates | Accepted updates are the ones that remain in the saved trajectory. Rejected updates are the attempted updates discarded when the trainer restores an earlier checkpoint. One rollback can discard many updates. |
| Held-out accuracy and score loss | Accuracy counts examples whose largest score selects the right label. Score loss sums squared differences from the one-hot target over all classes, averages across examples, and divides by two. |
| Top-two margin | The highest score minus the second-highest score for one addition. A narrow margin means a small shift in the scores can change the predicted sum. |
| RMS score change | Root mean square of the score differences between two saved models, computed over all held-out pairs and all possible output residues. |
| Error offset | The predicted residue minus the true residue, reduced modulo the clock size. On a 10-position clock, offsets 0, 1, and 9 mean correct, one position ahead, and one position behind. |
| Grokking and $\tau_{90}$ | Grokking is delayed generalization after the training data are already fit. $\tau_{90}$ records the first retained post-update checkpoint with at least 90% held-out accuracy. Read it alongside the training milestone and the actual window. [Definition](docs/DEFINITIONS.md#def-grokking) |
| Fourier IPR | The inverse participation ratio measures how concentrated the nonconstant Fourier power of the input weights is. A few frequencies can grow before held-out accuracy improves. The same rise can occur in runs that stay below the accuracy target. [Definition](docs/DEFINITIONS.md#def-fourier-ipr) |
| Depth and width | Depth counts learned maps, including the linear readout. Width gives the number of units in each hidden layer. The comparable-depth pilot uses 512 units for two maps, 224 × 224 for three, and 172 × 172 × 172 for four. |
| Tangent kernel $K$ | Measures how a gradient update on one input changes the output on another. The frozen-kernel prediction evaluates this using the pretrained geometry. [Definition](docs/DEFINITIONS.md#def-tangent-kernel) |
| Disposition and leakage | The disposition score measures the shared modeled behavior after accounting for the domain skill. Leakage compares the mean drop in that score on untouched domains with the drop on the fine-tuned domain. [Definition](docs/DEFINITIONS.md#def-leakage) |
| Topic separation $r$ | Scales the active one-hot topic coordinate while the content coordinates stay fixed. The two-layer input is $[r e_k,z,1]$. The attention model places the scaled coordinate in the first token. [Input encodings](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/879dff2dcb2f4a7e50ebaddce6b2dfadb2f6bb3e/results/spillover-distance-extension/REPORT.md#how-separation-enters-the-input) |

### One clock run, step by step

Take $p=59$, $\alpha=0.40$, $\gamma=4$, and seed 0. The pair $(52,13)$ has label 6 because 65 wraps to 6 on the clock. The split has 1,392 training pairs and 2,089 held-out pairs. The 90% held-out threshold therefore requires 1,881 correct predictions at a retained checkpoint. The run reached 90% held out at $\tau\approx 1{,}371.39$ and ended at 100% held-out accuracy. Function time records its accepted step sizes. The terminal time $\tau\approx 4{,}114.28$ comes from the scheduled post-crossing stop. [Raw-history manifest and matched context](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/results/modulus-comparison/larger-neighbors/REPORT.md)

Fourier features can represent the clock rule because the characters $\chi_k(a)=e^{2\pi i k a/p}$ satisfy $\chi_k(a)\chi_k(b)=\chi_k((a+b)\bmod p)$ for every integer $k$. Pairwise products can also be formed from squares using $2uv=(u+v)^2-u^2-v^2$. This gives a way to connect the square activation to the appearance of Fourier structure in the input weights. [Modular addition and the network](docs/SETUP.md) · [Derivations](docs/DERIVATIONS.md)

For either input block of one neuron, let $P_k=|\widehat w_k|^2$ be the power at nonconstant frequency $k$. Its Fourier IPR is $\sum_{k\ne0}P_k^2/(\sum_{k\ne0}P_k)^2$. Uniform power across $p-1$ frequencies gives $1/(p-1)$. Equal power on two conjugate frequencies gives $1/2$. The run-level metric averages over the neurons and input blocks, weighting each by its nonconstant power. [Fourier IPR computation](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/mfsafety/metrics.py#L11-L27)

### How the long trainer adjusts the step size

The long modular-addition trainer holds $\gamma$ fixed and starts with $\eta=0.4$ for $\gamma\leq1$ and $\eta=0.4/\gamma$ for $\gamma>1$. It checks for numerical instability every 2,000 updates, at the time cutoff, and when the training loss becomes nonfinite. If the loss or weights are nonfinite, or the loss exceeds twice its value at the previous stability checkpoint, it restores that checkpoint and halves $\eta$. On a stable check with equal or lower loss, it multiplies $\eta$ by 1.25 up to 0.4. The numerical limit triggers when the reduced step falls below $10^{-14}$ or adding it would leave $\tau$ unchanged in floating-point arithmetic. [Original long trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/scripts/run_grokking_long.py#L200-L218)

### Reading the comparisons

For two runs with different saved lengths, compare their curves up to the shorter endpoint. Use the last retained point at or before that shared boundary for accuracy and loss. A first threshold crossing uses the actual saved checkpoint, and the original histories retain the full available observations. The depth reports also test for a sustained intermediate plateau using at least three consecutive post-fit checkpoints between 25% and below 90%, spanning at least 100 $\tau$ with at most five percentage points of spread. [Matched depth methods](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7096353ecac28be324379be1924399a5b96156b9/results/depth-pilot/high-fraction/README.md)

The main clock sweeps and deeper-network comparisons use seed 0. The longer modulo-10 example repeats the same protocol with seeds 0, 1, and 2. Each seed has its own held-out set and initial weights. Loss can fall as predictions become closer to their targets even when the winning classes and accuracy stay fixed. The run tables report both measures and the exact retained horizons.

## Results at a glance

### Modular addition and the richness map

The modulo-59 map varies training fraction and richness at width 512. The original grid had 12 unfinished cells. Those cells and three additional richness columns bring the verified map to 182 settings. The phase map labels each cell by its first saved 90% held-out checkpoint or its observed coverage through the classification cutoff. [Expanded map and exact archive](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/docs/results_map.md)

![Expanded modulo-59 phase map by training fraction and richness](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/figures/B_map.png)

The higher-richness extension follows the same 14 training fractions at $\gamma=10,20,50,100,1000$. All 70 original windows have finished, including one previously archived reference. At 35% training, the common window through $\tau\approx 436.50$ gives 23.77% held out at $\gamma=10$ and 99.96% at $\gamma=20$. At 30% training, the $\gamma=50$ curve stayed between 48.46% and 52.11% held out from $\tau\approx 77.64$ through the original cutoff at $\tau=10{,}000$, where it ended at 49.82%. The $\gamma=1000$ run at the same fraction reached 90% at $\tau=0.4585$ and finished at 99.92%. [Higher-richness report and availability](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md)

All five low-fraction continuations finished. Each starts from the exact saved weights at τ = 10,000 and uses the original stopping rules with an extended cap of τ = 50,000. [Phase grid and exact histories](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/phase-grid.csv)

| Training fraction | Richness γ | Held out at τ = 10,000 | Longer endpoint τ | Held out at that endpoint | Total accepted updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30% | 10 | 1.60% | 50,000 | 1.60% | 1,045,109 |
| 30% | 20 | 4.19% | 50,000 | 4.19% | 1,927,784 |
| 30% | 50 | 49.82% | 31,777.62 | 100.00% | 2,737,095 |
| 30% | 100 | 66.52% | 50,000 | 66.52% | 10,118,240 |
| 35% | 10 | 21.65% | 50,000 | 23.33% | 1,202,488 |

At 30% training, the two richness settings share the same 2,437 held-out pairs. At the full cutoff, $\gamma=20$ had a 2.59 percentage point advantage over $\gamma=10$ and used 882,675 more accepted updates. [Matched checkpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/matched-richness.csv)

![Verified held-out crossings and saved observation windows at higher richness](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/phase-coverage.png)

![Held-out accuracy change in percentage points from gamma 10, at the shared original-window cutoff for each comparison](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/matched-richness.png)

Each cell compares the last saved held-out accuracy through the shared original window at the same training fraction. Positive values indicate a higher measured accuracy than the $\gamma=10$ baseline.

The 30%-training $\gamma=50$ run went from 1,214 of 2,437 held-out pairs correct at $\tau=10{,}000$ to all 2,437 correct at $\tau\approx10{,}314.89$, after another 22,000 accepted updates. A scheduled check armed its stopping rule at $\tau\approx10{,}592.54$. The run finished at $\tau\approx31{,}777.62$ after 2,737,095 accepted updates. All 92 saved observations from the first perfect score through the endpoint had 100% held-out accuracy. The two recoveries used matching history and weights and retained the original stopping target. Each resume restarted the stability-check interval and logging schedule. [Native endpoint and recovery history](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md#protocol-and-archived-states)

![Held-out accuracy in the low-training-fraction runs and their continuations beyond function time 10,000](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/longer-trajectories.png)

#### Which additions did the models get right?

At $\tau=50{,}000$, the 30%-training models both got 23 of the 2,437 held-out pairs right. Another 16 were right only at $\gamma=10$ and 79 only at $\gamma=20$. Both models missed 2,319 pairs. For $0+25\bmod 59$, the two models predicted 36 and 25. For $1+38\bmod 59$, they predicted 39 and 52. The larger $\gamma$ gained 63 correct answers overall. [All 2,437 predictions](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/pair-predictions.csv)

Each model answered exactly the same set of held-out pairs correctly at $\tau=10{,}000$ and $\tau=50{,}000$. Eleven wrong predictions changed to other wrong answers at $\gamma=10$ and one did so at $\gamma=20$. These comparisons use the two endpoint weight files for each setting at seed 0. [Reproduce the comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/pair_predictions.py)

The 35%-training $\gamma=10$ run had 490 of 2,263 held-out pairs correct at $\tau=10{,}000$ and 528 correct at $\tau=50{,}000$. It gained 45 correct answers and lost seven, a net gain of 38. [Gains and losses for each completed continuation](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/longer-pair-changes.csv) · [Explore the table in the tutorial](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#longer-pair-changes)

![Which ordered addition pairs each model solved, with counts for both models and for each model alone](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/pair-overlap.png)

At the original $\tau=10{,}000$ cutoff, the same 2,437 test pairs let us compare four richness settings. The models at $\gamma=10,20,50,100$ got 39, 102, 1,214, and 1,621 right. Of the 1,621 correct at $\gamma=100$, 1,014 were also correct at $\gamma=50$. There were 607 correct only at $\gamma=100$ and 200 only at $\gamma=50$. For $(0,1)$, the two models predicted 1 and 46. For $(0,5)$, they predicted 11 and 5. [Predictions and overlap counts](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md#four-richness-settings-at-the-original-cutoff) · [Look up an addition pair](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#held-out-sums-four)

![Counts and percentages of held-out sums that each pair of richness settings solved at function time 10,000](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/original-pair-overlap.png)

At 30% training, γ = 100 fit all 1,044 training pairs and ended the original window with 1,621 of 2,437 held-out pairs correct (66.52%), after 2,491,782 accepted updates. Its highest recorded held-out accuracy in that window was 71.89%. The continuation finished at its τ = 50,000 cutoff, with 1,621 of 2,437 correct (66.52%). The same 1,621 sums were correct at both endpoints. Three of the 816 mistakes changed to a different wrong answer. The per-pair table now includes the longer γ = 50 and γ = 100 predictions at each model’s own stopping time. [Original and longer native endpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md#the-last-longer-run-at-30-training) · [All 2,437 predictions](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/pair-predictions.csv)

At γ = 100, all 243 recorded evaluations from τ = 10,000 through the longer endpoint had exactly 1,621 correct held-out answers. [Retained evaluations and replay checkpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/score-changes.csv)

At its stopping time of τ ≈ 31,777.62, γ = 50 answered all 2,437 additions correctly. The nearest archived γ = 100 weights on each side solved 1,621 at τ ≈ 31,737.44 and 1,621 at τ ≈ 31,950.42. [Compare the checkpoint scores on the same held-out split](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/score-changes.csv)

For (58 + 0) mod 59, the true sum is 58. At γ = 100 the original prediction was 49. By τ ≈ 31,737.44 it had moved to 11. [Changes between wrong labels](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/wrong-label-switches.csv)

At the earlier checkpoint at τ ≈ 20,061.14, all 2,437 predictions matched the original cutoff, including the 816 wrong answers. [Intermediate pair comparison](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#double-window-predictions)

#### How far did the scores move?

We replayed 17 sets of weights on the same 2,437 held-out additions. At its longer endpoint γ = 50 had changed 1,223 predictions relative to τ = 10,000. The corresponding count at γ = 100 was 3. RMS score change is the square root of the mean squared change across all 2,437 × 59 output scores. It was 0.126676 for γ = 50 and 6.01784e-05 for γ = 100. The top-two margin measures the gap between the largest and second-largest scores for an input. [Measurements and margins at each checkpoint](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/score-changes.csv) · [Rebuild the score replay](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/replay_score_changes.py) · [Explore the score changes](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#phase-score-changes)

For example, (36 + 28) mod 59 equals 5. At γ = 100 the model predicted 2 at τ = 10,000 and 47 at τ ≈ 25,054.99. Both predictions counted as mistakes. Its top-two score margin at those saves was 2.14279e-05 and 5.72205e-06, respectively. [Individual changes between wrong labels](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/wrong-label-switches.csv) · [Graph of the two scores and higher-precision check](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/near-tie-scores.png)

![Changes in predicted sums and output scores from the original cutoff at richness 50 and 100](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/score-changes.png)

<details>
<summary>Trace the two competing scores for 36 + 28</summary>

![The signed gap between the scores for residues 2 and 47 on 36 + 28 changes sign in both precision checks](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/near-tie-scores.png)

</details>

#### Counting updates at extreme richness

The original six modulo-59 runs at 50% training and $\gamma$ from $100$ to $10{,}000{,}000$ each ended at 100% held out. The first 90% checkpoint moved from $\tau=1.704$ and 426 accepted updates at $\gamma=100$ to $\tau\approx 5.73\times10^{-6}$ and 2,935 accepted updates at $\gamma=10{,}000{,}000$. The report includes the exact retained step sizes and the updates discarded by each rollback. [Extreme-richness report and matched windows](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a8ef3b90caec3e0aec585a9f82c2cde97b51cb18/results/mod59-extreme-richness/REPORT.md)

![Held-out accuracy over function time and accepted updates with the actual step sizes](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/a8ef3b90caec3e0aec585a9f82c2cde97b51cb18/results/mod59-extreme-richness/compute-and-accuracy.png)

All 13 runs in the expanded sweep finished at 100% held-out accuracy. At $\gamma=10^{10}$ it came at $\tau\approx 5.40\times10^{-9}$, after 13,082 accepted updates. Across the six settings from $\gamma=750{,}000$ through $10^{10}$, $\gamma\tau_{90}$ ranged from about 54.0 to 57.3. For all three settings from $\gamma=10^8$ through $10^{10}$, held-out accuracy was 0.40% at update 1,214, the last observation before the fixed 1,279-update cutoff. The $\gamma=10^9$ run finished at 100% held out after 140,656 accepted updates. The $\gamma=10^{10}$ run also finished at 100% held out under the three-times-90% rule. It ended at $\tau\approx1.62\times10^{-8}$ after 519,740 accepted updates, with 89 rollbacks that discarded 159,937 attempted updates. [Fixed-budget comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a8ef3b90caec3e0aec585a9f82c2cde97b51cb18/results/mod59-extreme-richness/matched-windows.csv)

![Richness times the first held-out 90% function time and the accepted updates to that checkpoint](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/a8ef3b90caec3e0aec585a9f82c2cde97b51cb18/results/mod59-extreme-richness/thresholds-by-richness.png)

#### Following the Fourier boundary through $\tau=50{,}000$

At 50% training and $\gamma=1$, the first recorded 90% held-out crossing came at $\tau\approx 42{,}599.60$. The run ended at 90.52%. At 45% training and $\gamma=0.75$, the continuation ended at 1.83% held out near $\tau=50{,}000$. The grid's shared window with the earlier boundary references ends at $\tau\approx 30{,}000.38$. The report includes the recorded milestones and the four recovery checkpoints used to finish the interrupted runs. [Fourier boundary report and source audit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c00196b0bbdbcdb745c99c9baa7b59d908a82b00/results/boundary-followups/REPORT.md)

![Held-out accuracy and Fourier IPR for the completed modulo-59 boundary grid](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c00196b0bbdbcdb745c99c9baa7b59d908a82b00/results/boundary-followups/boundary-curves.png)

### Prime and composite clocks

The clock comparisons fix seed, width, and target training fraction within each study. In the larger 59/60 through 83/84 study at $\gamma=4$, all eight clocks reached 90% held out. At $\gamma=1.25$, modulo 72 crossed and ended at 98.81%, while modulo 71 ended at 85.59% at the same $\tau=10{,}000$ cutoff. Modulo 54 at $\gamma=10$ was the only one of 16 settings to reach 90% in the 47/48 and 53/54 study. The prime/composite comparison changes clock size, the number of classes and examples, and the number of parameters. [Larger-neighbor results](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/results/modulus-comparison/larger-neighbors/REPORT.md) · [47/48 and 53/54 at four richness values](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/results/modulus-comparison/midrange-neighbors/REPORT.md)

![Observed 90% held-out crossing times for six paired clock comparisons at two richnesses](figures/verified-neighbor-thresholds.png)

The plot uses the first post-update 90% held-out checkpoint inside each matched pair window. An open marker with an upward tick shows an unobserved crossing through that pair's actual shared boundary. [Underlying pair results](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/results/modulus-comparison/midrange-neighbors/pair-comparison.csv) · [Underlying larger-clock results](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/results/modulus-comparison/larger-neighbors/pair-comparison.csv)

#### Original matched modulus sweep

The two-layer square-activation modular-addition model was tested at every modulus from 5 through 15 and at the remaining primes through 59. The matched sweep uses width 512, target training fraction α = 0.40, zero weight decay, seed 0, and the same τ = 10,000 deadline at γ = 1.25 and 4.0. The two richnesses share a split and initialization at each modulus. At γ = 4.0, moduli 5, 12, 23, and 59 also have seed-1 and seed-2 checks.

All 52 settings ended at 100% training accuracy. At γ = 1.25, none of the 22 primary settings crossed 90% held-out accuracy. At γ = 4.0, p = 59 was the only primary setting to cross. Its three seeds reached 90% training accuracy by τ = 2.7 and first crossed 90% held out between τ ≈ 1,371 and 1,727. None of the sampled composite settings reached 90% held out. These results describe the tested split and training conditions.

[Protocol and archive](results/modulus-comparison/) · [Report and figures](results/modulus-comparison/REPORT.md) · [Editable run table](results/modulus-comparison/RUNS.md) · [Manifest and SHA-256 checksums](results/modulus-comparison/manifest.csv)

The small-clock extension adds γ = 0.4, 2, and 5 for every integer modulus from 5 through 15. Across the five richnesses, only two of 55 settings crossed 25% held-out accuracy after an update, both at p = 5. All three initialization-only crossings are reported separately. The extension tabulates saved observations at τ = 100, 1,000, and 10,000. [Small-clock protocol and results](results/small-clock-extension/) · [Threshold table](results/small-clock-extension/thresholds.csv)

<!-- clock-grid:start -->
#### Clock-size phase diagram at 40% training

At seed 0 the diagram has **60/60 priority cells, 100/100 cells across all ten richness levels at p = 53–62, and 316/410 cells across the 41-clock diagram**. The goal is to see when fitting the observed sums also predicts the missing sums. Choose a clock and richness to inspect its learning curve, adjust the time or update cutoff, and compare its first 90% crossing with its actual end. [Results and definitions](results/modulus-comparison/phase-coverage/README.md) · [All 410 settings](results/modulus-comparison/phase-coverage/clock-grid.csv) · [Interactive tutorial](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock-range=53-to-62#clock-size-phase-diagram)

![Clock size versus richness colored by best saved held-out accuracy](results/modulus-comparison/phase-coverage/clock-phase.png)
<!-- clock-grid:end -->

#### Longer and same-parity clock examples

At $\gamma=1.25$ the longer modulo-71 and modulo-72 runs ended at 95.07% and 100% held out at $\tau=20{,}000$. Modulo 71 first crossed 90% at $\tau\approx 13{,}104.40$. [Follow-up report and replay checks](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/results/modulus-comparison/clock-followups/REPORT.md)

At $\gamma=4$ both odd clocks had 100% held-out accuracy at their last checkpoints within the shared $\tau\approx 728.75$ window. The score losses for 73 and 75 were 0.104 and 0.06949. On the 75-clock the character at frequency $k=25$ repeats every 3 positions. Every nonconstant Fourier character on the 73-clock has period 73. [Matched accuracy and loss data](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/results/modulus-comparison/clock-followups/pair-comparison.csv)

![Follow-up held-out accuracy and score loss for the 71/72 and 73/75 clock pairs](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/results/modulus-comparison/clock-followups/figures/comparison.png)

#### Changing richness on a fixed clock

The completed study covers 41 clocks at both $\gamma=5$ and $\gamma=10$. The 82 records include 62 new runs and 20 historical references. The first saved 90% held-out checkpoint was recorded for 13 clocks at $\gamma=5$ and 15 at $\gamma=10$. At $\gamma=10$, moduli 41, 42, and 43 ended at 13.78%, 13.42%, and 11.36% held out after the full $\tau=10{,}000$ window. [Clock coverage and exact endpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/cae2e18509824fff3e6490274c4da0ee129a379b/results/modulus-comparison/high-richness-coverage/REPORT.md)

On the 55-clock, the common window through $\tau\approx 582.81$ gives held-out accuracies of 27.99% at $\gamma=5$ and 99.94% at $\gamma=10$. The $\gamma=5$ run continued and first reached 90% at $\tau\approx 1{,}463.71$. On the 56-clock, the $\gamma=5$ run ended at 59.25% held out at the full cutoff, and the $\gamma=10$ run first reached 90% at $\tau\approx 205.81$. [Matched measurements](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/cae2e18509824fff3e6490274c4da0ee129a379b/results/modulus-comparison/high-richness-coverage/REPORT.md#comparing-richness-within-one-clock)

![Changes in accuracy, score loss, and Fourier IPR when richness increases from five to ten on the same clock](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/cae2e18509824fff3e6490274c4da0ee129a379b/results/modulus-comparison/high-richness-coverage/matched-pairs.png)

#### Ten neighboring clocks on the same time budget

Does a run that learns the training sums also generalize around the same richness on neighboring clocks? We measured every integer modulus from 53 through 62 at six richness levels. Each entry uses seed 0, width 512, zero weight decay, and 40% of its ordered addition pairs for training. The 60 comparisons use the same deadline of τ = 10,000. Three times the first scheduled 90% crossing can end a run earlier.

| Richness γ | Clocks reaching 90% | Moduli reaching 90% | Best held-out accuracy across clocks |
| ---: | ---: | --- | ---: |
| 0.4 | 0/10 | — | 0.9%–1.5% |
| 1.25 | 0/10 | — | 1.3%–4.4% |
| 2 | 0/10 | — | 3.4%–41.1% |
| 4 | 4/10 | 59, 60, 61, 62 | 18.5%–100.0% |
| 5 | 7/10 | 55, 57, 58, 59, 60, 61, 62 | 36.4%–100.0% |
| 20 | 10/10 | 53, 54, 55, 56, 57, 58, 59, 60, 61, 62 | 99.9%–100.0% |

![Held-out curves for clocks 55–58 at three richness settings](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/177f5e260fb8af7db62faa67ed745f37fd06c865/results/modulus-comparison/phase-coverage/clock-curves.png)

At γ = 1.25, clocks 55–58 fit every training sum and finished with fewer than 3% of their held-out sums correct. At γ = 20, modulo 53 solved all 1,685 held-out additions by its native endpoint near τ = 97.28. The first column of accuracy in the full run table reports the paired initialization. The table’s peak and first crossing use post-update observations by default. Move the observation-time or accepted-update slider to compare the same budget across clocks. [Interactive diagram](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock-range=53-to-62#clock-size-phase-diagram) · [Pinned 60-cell comparison and definitions](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/177f5e260fb8af7db62faa67ed745f37fd06c865/results/modulus-comparison/phase-coverage/README.md) · [Latest coverage across all 41 clocks](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/results/clock-size-phase-coverage/results/modulus-comparison/phase-coverage/clock-grid.csv)

##### Four more richness levels on the same ten clocks

The four additional settings bring the neighboring-clock comparison to 100 measured cells. At γ = 10, modulo 53 was the only one of these ten clocks to stay below 90% held-out accuracy through τ = 10,000. Every clock crossed at γ = 50, 100, and 1,000.

| Richness γ | Clocks reaching 90% | Moduli reaching 90% | Best held-out accuracy across clocks |
| ---: | ---: | --- | ---: |
| 10 | 9/10 | 54, 55, 56, 57, 58, 59, 60, 61, 62 | 83.9%–100.0% |
| 50 | 10/10 | 53, 54, 55, 56, 57, 58, 59, 60, 61, 62 | 100.0%–100.0% |
| 100 | 10/10 | 53, 54, 55, 56, 57, 58, 59, 60, 61, 62 | 100.0%–100.0% |
| 1000 | 10/10 | 53, 54, 55, 56, 57, 58, 59, 60, 61, 62 | 100.0%–100.0% |

![Function time and accepted updates at the first observed 90% crossing on clocks 53–62](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/5b4bdffdfaa57143b28f704cd2e378e6373a3b73/results/modulus-comparison/phase-coverage/crossing-budgets.png)

The same milestone can look different on the function-time and update-count scales. At γ = 50, the ten clocks took 508–605 accepted updates to reach 90%, at function times from 4.064 to 4.840. At γ = 1,000, the ten clocks took 479–539 updates, at function times from 0.0958 to 0.1078. Each dot is one clock on its seed-0 split. A median uses only runs with a recorded crossing.

At γ = 20, modulo 47 peaked at 1,065 of 1,325 held-out sums (80.4%) in 466,161 updates through τ = 10,000. Modulo 48 first reached 90% at update 4,228 (τ = 97.125). At γ = 50 both clocks crossed, at updates 679 and 605, respectively. This comparison uses one split per clock.

To inspect that pair, start with clocks 47 and 48. The two menus cover all 41 clock sizes. Select richness levels, then move the cutoff to see which crossings survive at a shared budget. The downloadable figure distinguishes a missing run, an initialization-only record, a short window, and a run that stayed below the target through the deadline. [Two-clock comparison](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=47&richness-right=48#clock-richness-comparison) · [Wider clock figure](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/5b4bdffdfaa57143b28f704cd2e378e6373a3b73/results/modulus-comparison/phase-coverage/clock-crossings.png) · [Pinned study, data, and definitions](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/5b4bdffdfaa57143b28f704cd2e378e6373a3b73/results/modulus-comparison/phase-coverage/README.md)

##### One held-out sum on clock 43

The correct answer to 0 + 40 modulo 43 is 40. The γ = 20 model predicted 40, the γ = 50 model predicted 20, and the γ = 1,000 model predicted 40. This was the only one of 1,109 held-out additions that γ = 20 solved and γ = 50 missed. The γ = 50 model solved 518 other pairs that γ = 20 missed, for a net gain of 517. The models used the same 740 training pairs. Each prediction comes from its model’s native endpoint.

The fourth clock-43 model, γ = 100, solved 894 of 1,109 held-out sums after 2,492,312 accepted updates at τ = 10,000. On 0 + 40 it predicted 40. The γ = 50 and γ = 100 models both solved 882 pairs. Only γ = 50 solved 200, only γ = 100 solved 12, and both missed 15. [Four-model counts and checkpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/ab7787f023f81ccdf61abb0935430d276ba77dca/results/modulus-comparison/phase-coverage/clock43-summary.json)

![Changes in correctness for the same held-out sums on clock 43](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/ab7787f023f81ccdf61abb0935430d276ba77dca/results/modulus-comparison/phase-coverage/clock43-examples.png)

Select any held-out sum, or just the pairs where the models gave different answers. The table gives the predicted residue, the correct answer, and each model’s training budget. [Interactive worked example](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock43-pair=0-40#clock43-pair-example) · [Results, definitions, and reproduction](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/ab7787f023f81ccdf61abb0935430d276ba77dca/results/modulus-comparison/phase-coverage/README.md#the-same-held-out-sum-on-clock-43) · [Every prediction](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/ab7787f023f81ccdf61abb0935430d276ba77dca/results/modulus-comparison/phase-coverage/clock43-heldout.csv)

##### When fitting the training sums carries over to new sums

At γ = 2, clocks 58, 71, and 72 first reached 90% training accuracy at τ = 2.6, 4.6, and 5, respectively. Clock 58 peaked at 213 of 2,018 held-out sums through τ = 10,000. Clocks 71 and 72 first reached 90% on held-out sums after 5,269 and 4,413 accepted updates. Both eventually solved every held-out sum.

![Training and held-out accuracy on clocks 58, 71, and 72 at richness 2](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/e016fcc09bdea1b86b38bdb6ce6ebe5f15463527/results/modulus-comparison/phase-coverage/clock-size-delayed-generalization.png)

On clock 72 the model solved all 2,074 training sums at update 452, then 1,591 at update 479, and all 2,074 again at update 508. [Inspect the middle checkpoint](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=2&clock-update=479#modulus-run-panel) · [Compare clocks 58 and 72](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=58&richness-right=72&richness-gamma=2#clock-richness-comparison) · [Reproduce the first 508 updates](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/e016fcc09bdea1b86b38bdb6ce6ebe5f15463527/results/modulus-comparison/phase-coverage/replay_clock72.py)

##### How the accuracy ranking changes between two saved updates

At γ = 1,000, clock 42 went from 86/1,058 correct held-out sums at update 479 to 1,054/1,058 at update 962. Clock 43 went from 64/1,109 to 1,103/1,109 over those same updates. These are the same held-out pairs within each clock. Of the four richness settings, γ = 1,000 ranked last on both clocks at update 479 and first at update 962.

![Accuracy on the two clocks at the same accepted updates](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/f6ab659438be320eb7307057fc5ae2cdbd5c1a18/results/modulus-comparison/phase-coverage/clock-42-43-update-counts.png)

[Start at update 479](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=479#clock-richness-comparison) · [Move to update 962](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=962#clock-richness-comparison) · [Replay the eight models](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f6ab659438be320eb7307057fc5ae2cdbd5c1a18/results/modulus-comparison/phase-coverage/replay_update_comparison.py)

##### How precisely can a saved checkpoint date a crossing?

At γ = 2, clocks 72 and 73 first recorded 90% held-out accuracy at the same saved update, 4,413. I replayed the two original models and measured all 8,828 states, including both initializations. Clock 72 first crossed at update 4,376, with 2,801 of 3,110 held-out sums correct. Clock 73 first crossed at update 4,409, with 2,879 of 3,197 correct. Both models fell below 90% on the next update.

![First held-out crossings at the resolution of a single accepted update](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/c735ecd66089abdf1b159c5557c1fa3262a5770b/results/modulus-comparison/phase-coverage/clock-72-73-resolution.png)

[Step through clock 72’s crossing](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?crossing-update=4376#clock-crossing-resolution) · [Step through clock 73’s crossing](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?crossing-update=4409#clock-crossing-resolution) · [Every reading](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c735ecd66089abdf1b159c5557c1fa3262a5770b/results/modulus-comparison/phase-coverage/clock-72-73-updates.csv) · [Reproduction](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c735ecd66089abdf1b159c5557c1fa3262a5770b/results/modulus-comparison/phase-coverage/replay_crossing_resolution.py)

##### Does reversing a held-out addition change the answer?

On clock 41 at γ = 50, the model answered 3 for 0 + 3 and 27 for 3 + 0. Both orders were held out. Addition has the same target in both directions, while the model learns a separate input weight for each position. I counted each pair of unequal operands once whenever both orders were held out.

| Clock | Both correct | Exactly one correct | Neither correct | Pairs |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 79 | 138 | 76 | 293 |
| 42 | 281 | 25 | 0 | 306 |
| 43 | 304 | 19 | 0 | 323 |

The three models use the same richness and training fraction. Clock 41 ran for 886,743 accepted updates. Clocks 42 and 43 each ran for 5,903. The figures describe each model’s native endpoint on its own test set.

![Correctness for the two directions of a held-out addition on three clocks](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/5e1d2af1a6a1f2f6e67d902aedd4ed903a0ae9ab/results/modulus-comparison/phase-coverage/clock-reversed-additions.png)

[Try both operand orders](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?reverse-clock=41&reverse-pair=0-3#clock-reversed-additions) · [All 3,176 ordered test predictions](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/5e1d2af1a6a1f2f6e67d902aedd4ed903a0ae9ab/results/modulus-comparison/phase-coverage/clock-reversed-additions.csv) · [Recompute from the weights](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/5e1d2af1a6a1f2f6e67d902aedd4ed903a0ae9ab/results/modulus-comparison/phase-coverage/reverse_additions.py)

##### Clock 75 at 12,000 and 25,001 accepted updates

I trained two models on the same 2,250 sums, changing richness from 0.4 to 1.25. Both had 100% training accuracy at each matched update. The remaining 3,375 sums were held out in both runs.

| Accepted updates | Held-out correct at γ = 0.4 | Held-out correct at γ = 1.25 |
| ---: | ---: | ---: |
| 12,000 | 56/3,375 | 3,358/3,375 |
| 25,001 | 89/3,375 | 3,375/3,375 |

At update 12,000 the models had reached τ = 4,800 and 4,640, respectively. The original higher-richness history jumps from update 24,965 to 25,064. I replayed it to score update 25,001 exactly. Both complete replays reproduced the original terminal weights.

![Held-out accuracy on clock 75 at two matched update counts](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/3bdaf70f28c72aebfa50c3c58a102fb29fe5f826/results/modulus-comparison/phase-coverage/clock75-matched-updates.png)

[Inspect update 12,000](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock75-update=12000#clock75-matched-updates) · [Inspect update 25,001](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock75-update=25001#clock75-matched-updates) · [Exact counts and losses](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/3bdaf70f28c72aebfa50c3c58a102fb29fe5f826/results/modulus-comparison/phase-coverage/clock75-matched-updates.csv) · [Reproduce both models](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/3bdaf70f28c72aebfa50c3c58a102fb29fe5f826/results/modulus-comparison/phase-coverage/replay_clock75.py)

#### Two composite clocks at very high richness

All eight runs finished. Both clocks used a 40% training split, width 512, and seed 0. On modulo 10, γ = 20, 50, 100, and 1,000 each fit all 40 training pairs and missed all 60 held-out pairs at τ = 10,000. Reaching that cutoff took 470,705 accepted updates at γ = 20 and 213,898,640 at γ = 1,000, a factor of 454.4. The corresponding held-out score losses were 0.7545 and 0.9720. [Update counts and score losses](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/manifest.csv)

On modulo 54, the γ = 1,000 model first reached 90% held out at τ ≈ 0.0958 and ended at 100% under the planned early stop at τ ≈ 0.2876. The comparison includes six earlier references and a separate matched time window for each clock. [Verified comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/REPORT.md)

After a disk-full interruption, modulo 10 at γ = 1,000 resumed from the last matching history and weights at τ ≈ 3,779.16. A second resume used the exact saved pair at τ ≈ 5,563.30. Each restart began a new stability-check interval and logging schedule. The retained history gives cumulative function time and accepted updates. The native `runtime_s` field measures wall-clock seconds since the most recent process started. The exact number of rollbacks across all three segments is unavailable. [Recovery records and native endpoint](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/REPORT.md#checkpoint-recovery)

![Training and held-out accuracy, score loss, and Fourier IPR for the high-richness clock comparison](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/stress-curves.png)

![Accepted updates and held-out score loss at a common cutoff across four richness values on modulo 10](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/modulo10-accepted-updates.png)

#### How many accepted updates did clocks 10 and 41 use?

At γ = 1,000 both models used seed 0, width 512, and 40% training. Clock 10 solved 0/60 held-out sums after 213,898,640 accepted updates at τ = 10,000. Clock 41 first reached 90% held-out accuracy after 679 updates at τ = 0.0679. Its three-times-90% stop came after 2,030 updates, with 1,006/1,009 correct. Clock 10 used 40 training sums and clock 41 used 672.

![Recorded update counts on the measured clocks at richness 100 and 1,000](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/8ad63086dcfd4678b34782c6bbbb05195e7b493c/results/modulus-comparison/phase-coverage/clock-high-richness-updates.png)

[Compare clocks 10 and 41 at γ = 1,000](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=10&richness-right=41&richness-gamma=1000#clock-richness-comparison) · [All measured checkpoint budgets at this revision](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/8ad63086dcfd4678b34782c6bbbb05195e7b493c/results/modulus-comparison/phase-coverage/README.md#how-many-updates-are-in-each-high-richness-observation-window)

##### How many updates were tried and discarded on clock 38?

The clock-38 model at γ = 1,000 retained 2,232 updates. I replayed the trainer and counted 2,546 calls to its update function. It restored its starting weights after 85 calls, lowered the step size, and restored them again after another 229. After each restoration it solved 20/866 held-out sums. The final model solved 861/866. The replay matched the starting weights after both restorations and reproduced both final weight arrays byte for byte.

![Two returns to the clock-38 starting weights before the retained trajectory](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/23670ae85caa934c9b276736a23672f3690be5f9/results/modulus-comparison/phase-coverage/clock38-update-attempts.png)

[Step through the three stages](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock38-stage=1#clock38-update-attempts) · [Update counts](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/23670ae85caa934c9b276736a23672f3690be5f9/results/modulus-comparison/phase-coverage/clock38-update-attempts.csv) · [Replay the run](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/23670ae85caa934c9b276736a23672f3690be5f9/results/modulus-comparison/phase-coverage/replay_clock38.py)

#### A longer modulo-10 example across three seeds

At γ = 20 and 40% training, we tested whether the seed-0 result carried over to two more seeds and a five-times-longer training window. Each seed assigns 40 ordered pairs to training and 60 to evaluation, and also determines the initial weights. Each eligible continuation starts from its own exact τ = 10,000 weights. One additional correct held-out answer is 1/60, or about 1.67 percentage points. All three models fit all 40 training additions and missed all 60 held-out additions at both τ = 10,000 and τ = 50,000. Within each seed, every held-out prediction was identical at the two endpoints. For seed 0, 8,744 of 15,360 stored weight values changed. Replaying its 600 held-out scores in higher precision gave a largest absolute change of 5.47e-07. [Per-seed report and raw checkpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/longer-seed-examples/REPORT.md) · [Look up an addition for any of the three seeds](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#clock-seed-examples)

| Seed | Held-out correct at original endpoint | Held-out correct at longer endpoint | Longer endpoint τ | Gained / lost | Changed wrong answer | Score loss, original → longer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0/60 | 0/60 | 50,000 | 0 / 0 | 0 | 0.75452 → 0.75452 |
| 1 | 0/60 | 0/60 | 50,000 | 0 / 0 | 0 | 0.75980 → 0.75980 |
| 2 | 0/60 | 0/60 | 50,000 | 0 / 0 | 0 | 0.71335 → 0.71335 |

![Held-out accuracy, training accuracy, and held-out score loss on modulo 10 across three seeds](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/longer-seed-examples/longer-seeds.png)

For (0 + 1) mod 10, the correct answer is 1. The seed-0 model predicted 2 at both endpoints. The offset (prediction − true sum) mod 10 measures the error in positions around the clock. All nine wrong offsets appeared at every original and longer endpoint. [Every held-out prediction](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/longer-seed-examples/held-out-predictions.csv) · [Replay the weights](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/longer-seed-examples/replay_sums.py)

![Counts of correct answers and each clock-error offset at the saved endpoints](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/longer-seed-examples/error-offsets.png)

### Comparing learned-map depths

#### Three-layer and matched-depth pilots

Modulo 59, target α = 0.40, seed 0, and zero weight decay were held fixed to compare the two-layer square-activation model with three learned maps and two square hidden layers. The parameter-count-nearby pilot uses 224 units in each hidden layer at γ = 1.25, 4.0, and 5.0, with the same bridge normalization across richnesses. The archived two-layer runs crossed 90% held out at τ ≈ 1,371 at γ = 4.0 and τ ≈ 978 at γ = 5.0. The three primary pilot runs had no 90% held-out crossing in the same window. All three primary pilots logged 100% train accuracy in that window. The primary shared window ends at τ ≈ 1,424.

[Model and protocol](results/depth-pilot/README.md) · [Results and curves](results/depth-pilot/REPORT.md) · [Manifest and SHA-256 checksums](results/depth-pilot/manifest.csv)

The matched-depth extension adds four learned maps with three 172-unit square hidden layers (89,612 parameters). It compares all three depths at α = 0.40 across γ = 1.25, 4.0, and 5.0, and at α = 0.50, 0.60, and 0.70 at γ = 5.0. The new three- and four-layer fraction runs had no 90% held-out crossing in their matched windows. [Matched-depth protocol and report](results/depth-pilot/matched-depth/) · [Exact manifest](results/depth-pilot/matched-depth/manifest.csv)

#### Higher training fractions

At 80% and 90% training, all six archived two-map references at $\gamma=0.75,2,5$ reached 90% held-out accuracy, and each ended at 100%. The twelve three- and four-map runs reached 99% training accuracy inside the corresponding shared windows. Their highest held-out accuracy strictly after fitting across their full saved windows was 2.59%. The longer 90%-training comparison at $\gamma=5$ used a shared cutoff of $\tau=10{,}000$. The last observed held-out accuracies were 100.00%, 0.29%, and 0.86% for two, three, and four maps. The two-map run reached 90% held out at $\tau\approx 38.32$. [High-fraction comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7096353ecac28be324379be1924399a5b96156b9/results/depth-pilot/high-fraction/REPORT.md) · [Longer depth comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a2532cd7f7d9da481ca5f8ed869f9f41c1c06d94/results/depth-pilot/long-90-percent/REPORT.md)

![Training and held-out accuracy for two, three, and four learned maps over the longer shared window](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/a2532cd7f7d9da481ca5f8ed869f9f41c1c06d94/results/depth-pilot/long-90-percent/figures/accuracy.png)

![Training and held-out loss for two, three, and four learned maps over the longer shared window](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/a2532cd7f7d9da481ca5f8ed869f9f41c1c06d94/results/depth-pilot/long-90-percent/figures/loss.png)

#### Three and four maps at high richness

Does fitting every training sum imply the network learned the clock rule? Six runs share seed 0, modulo 59, and the same 3,133 training and 348 held-out ordered pairs. Three learned maps use two 224-unit hidden layers, and four maps use three 172-unit hidden layers. Each model fit all 3,133 training sums within 16,000 attempted updates.

| Richness γ | Held-out correct, three maps | Held-out correct, four maps |
| --- | --- | --- |
| 100 | 348/348 | 2/348 |
| 1,000 | 348/348 | 347/348 |
| 10,000 | 348/348 | 348/348 |

![Held-out accuracy and score loss across the six fixed-split runs](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/held-out-trajectories.png)

The horizontal axis counts the gradient updates retained after stability checks. Function time τ sums their step sizes. At γ = 10,000, the four-map network solved every held-out sum by τ ≈ 0.0003894. The three-map model’s last saved observation by that cutoff was step 605, with 2/348 correct. At 10,000 accepted updates, both scored 348/348. The [tutorial’s shared-cutoff slider](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#high-richness-depth) shows both readings. The [threshold figure](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/milestone-times.png), [exact cutoffs](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/matched-windows.csv), and [full replay](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/replay-checks.csv) give the times and verification for this seed.

### Disposition-world leakage

The toy task gives each domain a separate skill term and all domains a shared disposition direction. Fine-tuning flips the disposition labels on domain 1. At domain distance $r=6$, measured leakage was 0.60 at $\gamma=0.01$, matching the frozen-kernel prediction to the table's precision. At $\gamma=3$, the measured value was 0.05 and the prediction was 0.13. The report gives the seed variation, restore conditions, and width checks. [Part A results](docs/results_A.md)

For four topics, write $\Delta m_k=m_k^{\mathrm{pre}}-m_k^{\mathrm{post}}$ for the drop on topic $k$. The leakage calculation averages $\Delta m_2,\Delta m_3,\Delta m_4$ and divides by $\max(\Delta m_1,10^{-9})$. The frozen-kernel comparison applies the same calculation to the disposition scores predicted from the pretrained weights. [Two-layer calculation](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/run_spillover.py#L140-L149)

![Leakage versus domain separation with a frozen-kernel comparison](figures/A_leakage_vs_r.png)

At $r=5$ and $\gamma=0.5$, the measured two-layer leakage averaged 0.155 across three seeds, with a sample standard deviation of 0.012. This means the mean drop on the three untouched topics was about 15.5% of the drop on the fine-tuned topic. The frozen-kernel prediction averaged 0.599. The wider-separation archive also gives seed-0 attention runs. For example, at $\gamma=0.1$ their measured leakage was 0.530, 0.436, 0.361, and 0.325 for $r=4,5,6,7$, respectively. [Wider-separation report and run table](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/37d79001de9aec8844b3edf15e6d3f438eba1ea0/results/spillover-distance-extension/REPORT.md)

![Measured and frozen-kernel leakage as the topics move farther apart in the two-layer and attention models](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/37d79001de9aec8844b3edf15e6d3f438eba1ea0/results/spillover-distance-extension/matched-spillover.png)

The full wider-separation sweep adds 42 two-layer runs and five attention-head runs at each of $r=5,7,8$. At $r=8$ and $\gamma=0.01$, the measured and frozen-kernel leakage averages for the two-layer model were 0.540 and 0.543. At $r=8$ and $\gamma=1$, the averages were 0.034 and 0.628. Each estimate uses seeds 0, 1, and 2. The attention-head model at $r=8$ and $\gamma=1$ gave 0.122 measured leakage and 0.180 predicted at seed 0. [Complete sweeps and per-topic results](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/37d79001de9aec8844b3edf15e6d3f438eba1ea0/results/spillover-distance-extension/REPORT.md)

### Transformer and in-context checks

The transformer extension compares mean-field attention, a standard one-layer transformer, and an in-context learner. In the ten archived zero-decay modular-addition transformer runs summarized in the transformer report, the first recorded 90% held-out crossing was unobserved. The attention model's best final held-out accuracy was 76.1%. Its figure shows the split's swapped-pair coverage alongside accuracy and Fourier concentration. [Transformer models and hypotheses](docs/TRANSFORMERS.md) · [Transformer results](docs/results_transformers.md)

![Training and held-out trajectories for modular addition with mean-field attention](figures/T_B_grokking.png)

The four additional modulo-23 attention runs use 256 heads and the same 70% training split. At $\gamma=0.75,3,5,10$ the final held-out accuracies were 64.78%, 67.92%, 66.04%, and 71.70%. The $\gamma=5$ and 10 runs reached the update budget first and ended at $\tau\approx 2{,}363.44$ and $680.00$. The report gives the shared observation window, post-fit plateaus, and the final measurements recomputed from the saved weights. [Four-run attention follow-up](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/b0a1f96f5e195297bf30fd747eac771055952a91/results/tf_B/richness-followups/REPORT.md)

![Attention-head generalization at four additional richness settings with the common observation window](https://raw.githubusercontent.com/michellejdong/from-mean-field-neural-networks-to-LLMs/b0a1f96f5e195297bf30fd747eac771055952a91/results/tf_B/richness-followups/curves.png)

## Experiment archives

| Study | What to open |
| --- | --- |
| Wide modulo-59 richness grid | [Reproduction notes and summary](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/docs/results_map.md) |
| Higher richness across the 14 original training fractions | [Phase coverage and matched windows](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md) · [Review and later snapshots](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/26) |
| Extreme richness at 50% training | [Function time, accepted steps, and stability records](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a8ef3b90caec3e0aec585a9f82c2cde97b51cb18/results/mod59-extreme-richness/REPORT.md) · [Review](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/28) |
| Fourier boundary through $\tau=50{,}000$ | [Continuations, comparisons, and source audit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c00196b0bbdbcdb745c99c9baa7b59d908a82b00/results/boundary-followups/REPORT.md) |
| Moduli 5–15 and primes through 59 | [Sweep report](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/db8c38f86829c894b9c786d86cdbf989d0f609d9/results/modulus-comparison/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/db8c38f86829c894b9c786d86cdbf989d0f609d9/results/modulus-comparison/manifest.csv) |
| Two richnesses on 23/24, 31/32, 37/38, and 41/42 | [Pair report](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/287082a08c9b07008be4c1c571c54f60bbffcd80/results/modulus-comparison/adjacent-pairs/REPORT.md) |
| Two richnesses on 59/60, 61/62, 71/72, and 83/84 | [Pair report](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/results/modulus-comparison/larger-neighbors/REPORT.md) |
| Four richnesses on 47/48 and 53/54 | [Report and coverage](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/results/modulus-comparison/midrange-neighbors/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/results/modulus-comparison/midrange-neighbors/manifest.csv) |
| Longer 71/72 runs and odd clocks 73/75 | [Report and curves](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/results/modulus-comparison/clock-followups/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/results/modulus-comparison/clock-followups/manifest.csv) |
| Same-clock comparisons at $\gamma=5$ and $\gamma=10$ | [Matched measurements and curves](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/cae2e18509824fff3e6490274c4da0ee129a379b/results/modulus-comparison/high-richness-coverage/REPORT.md) · [Review](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/23) |
| Very high richness on clocks 10 and 54 | [Verified comparison and archived checkpoints](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/09859dcf75d58058a2712f4d45844fdf3577c043/results/modulus-comparison/very-high-richness/REPORT.md) · [Review and later snapshots](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/25) |
| Two, three, and four learned maps at 40–70% training | [Matched-depth report](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fd42bdc0b3ecc9438ccd597ee72ba7cae78bd73c/results/depth-pilot/matched-depth/REPORT.md) |
| Depth at 80% and 90% training | [Report and reversed-pair check](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7096353ecac28be324379be1924399a5b96156b9/results/depth-pilot/high-fraction/REPORT.md) |
| Longer depth comparison at 90% and $\gamma=5$ | [Report and continuation checks](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a2532cd7f7d9da481ca5f8ed869f9f41c1c06d94/results/depth-pilot/long-90-percent/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/a2532cd7f7d9da481ca5f8ed869f9f41c1c06d94/results/depth-pilot/long-90-percent/manifest.csv) |
| Ten neighboring clocks on the 40% split | [Six richness levels](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/177f5e260fb8af7db62faa67ed745f37fd06c865/results/modulus-comparison/phase-coverage/README.md) · [All 410 settings](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/177f5e260fb8af7db62faa67ed745f37fd06c865/results/modulus-comparison/phase-coverage/clock-grid.csv) · [Review](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/30) |
| Three and four maps at 90% training and γ = 100, 1,000, 10,000 | [Six-run report and figures](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7fa021647785630689be347b4bd40c716c931ede/results/depth-pilot/high-richness-90-percent/manifest.csv) · [Review](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/29) |
| Fine-tuning spillover at wider topic separations | [Complete two-layer and attention sweeps with per-topic results](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/37d79001de9aec8844b3edf15e6d3f438eba1ea0/results/spillover-distance-extension/REPORT.md) · [Review](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/pull/22) |
| Additional attention-head generalization runs | [Report and curves](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/b0a1f96f5e195297bf30fd747eac771055952a91/results/tf_B/richness-followups/REPORT.md) · [Manifest](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/b0a1f96f5e195297bf30fd747eac771055952a91/results/tf_B/richness-followups/manifest.csv) |

The run manifests record the actual saved endpoint and the SHA-256 of each history and checkpoint. Raw JSON gives the sampled time, step size, train and held-out accuracy and loss, and Fourier IPR for the modular-addition runs. The weight bundles hold the final maps. Pair and depth tables give the thresholds and comparison windows used in the summaries. [Archive conventions](docs/EXPERIMENTS.md#reading-the-archived-runs)

### Follow a point from the plot to the archive

1. Open the comparison table and note its shared cutoff, last observed time, and richness. A run's last observed time can precede the shared cutoff when it was logged on a coarser schedule.
2. Use the manifest to find its raw history, saved weights, and source revision. The history records the observation used in the table. The saved weights allow a separate check of the endpoint on the seeded split.
3. Check the stop reason before comparing final accuracies. A planned time limit, an update budget, and a stop after crossing a target can all produce different saved horizons.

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

### Continue a saved run in a separate directory

To continue the 30%-training modulo-59 run at $\gamma=10$, start at the root of the phase-study checkout. The original JSON and matching weights are together in `results/high-richness-wide-sweep/runs/`. Apply the study’s measurement patch once in a clean checkout to record rollback events and the native stopping reason. [Original checkpoint and trainer notes](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/REPORT.md#protocol-and-archived-states)

```bash
git apply results/high-richness-wide-sweep/rollback-observations.patch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
baseline=results/high-richness-wide-sweep/runs/grok_p59_f0.3_g10.0_wd0.0_N512_s0_long.json
python scripts/run_grokking_long.py --resume "$baseline" --tau_max 50000 \
  --no_stop --stop_factor 3 --save_every_s 120 --outdir /tmp/grokking-continuation
```

The separate output directory preserves the original checkpoint. In this recipe `--no_stop` disables the saturation-and-stable-IPR rule. The trainer can still stop at three times the first recorded 90% held-out time or at its numerical stability limit.

### Rebuild the held-out pair comparisons

Run these commands from the phase-study checkout with NumPy and Matplotlib installed. The first verifies the weights and rebuilds the two overlap figures, per-pair predictions, and the gains and losses for every finished continuation. The second prints a CSV comparison for the 30%-training γ = 100 run, including the status and times of the archived weights. [Phase-study files and script](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/pair_predictions.py)

```sh
OPENBLAS_NUM_THREADS=1 python results/high-richness-wide-sweep/pair_predictions.py
OPENBLAS_NUM_THREADS=1 python results/high-richness-wide-sweep/pair_predictions.py --compare 0.30 100
```

## Long-run recipes from the original project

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

Raw run histories are JSON with the configuration and logged observations. `*_weights.npz` holds final weights.
For Part A, `*_neurons.npz` holds pre- and post-fine-tuning weights in float16 and the per-neuron change matrix D.
The newer CSV manifests link the exact histories, checkpoint files, and hashes.

## Conventions

- Time is [function-time](docs/DEFINITIONS.md#def-function-time) τ = Σ_t η_t. [Grokking](docs/DEFINITIONS.md#def-grokking) runs start at η = 0.4/γ for γ > 1; long runs then
  adapt η up to 0.4. Part A caps the step by the [kernel](docs/DEFINITIONS.md#def-tangent-kernel)'s top eigenvalue.
- [Leakage](docs/DEFINITIONS.md#def-leakage) = mean drop of the [disposition score](docs/DEFINITIONS.md#def-disposition-score) on [domains](docs/DEFINITIONS.md#def-domain) 2..K ÷ drop on domain 1.
- At γ = 0.01, the measured mean leakage agrees with the frozen-kernel prediction at the displayed precision in the original distance grid. [Part A results](docs/results_A.md#leakage-vs-domain-distance-mean--sd-kernel-prediction)

## Original project log

See `CHANGELOG.md`. Day 1: code and pilots. Night of Nov 26: ~310 runs (Part A error bars, conditions, [width](docs/DEFINITIONS.md#def-width),
[readout-only](docs/DEFINITIONS.md#def-readout-only); Part B phase diagram, boundary runs). Nov 26 afternoon: the (α, γ) [grokking](docs/DEFINITIONS.md#def-grokking) map (128 runs) and
the α = 1 control; Part A at 14 [richness](docs/DEFINITIONS.md#def-richness) values from 0.01 to 10 (252 [baseline](docs/DEFINITIONS.md#def-baseline) runs); theory pages, derivations,
explanatory figures, a website with clickable definitions. Nov 27: related work, the path to LLMs, references,
outline. Nov 28: the transformer extension (three models, `docs/TRANSFORMERS.md`): the [kernel](docs/DEFINITIONS.md#def-tangent-kernel) rule for emergent
misalignment carries over to attention and to an in-context learner, aligned examples in the prompt protect mainly in
the [rich regime](docs/DEFINITIONS.md#def-rich-regime), and none of the ten plain-gradient-descent transformer runs reached 90% test accuracy at a logged evaluation. The [experiment archives](#experiment-archives) include the later clock, depth, attention, spillover, and longer modular-addition studies.
