# Adjacent prime and composite clocks

All 16 runs reached the common τ = 10,000 cutoff and ended at 100% train accuracy. Across the eight prime histories and eight composite histories, no held-out checkpoint after an update reached 25%. The highest post-update held-out accuracy was **4.66%** for modulus 41 at γ = 4.0, observed at τ ≈ 648.28. The highest among the new composite runs was **3.69%** for modulus 42 at γ = 4.0, at τ ≈ 727.50. [Methods and reproduction](README.md) · [Run manifest](manifest.csv) · [Thresholds](thresholds.csv) · [Matched measurements](pair-comparison.csv)

## Matched settings and factorization

| Prime | Composite | Composite factorization | Prime train / held out | Composite train / held out | Prime / composite chance | Composite nonzero frequencies with full period |
| --- | --- | --- | --- | --- | --- | --- |
| 23 | 24 | 2³ × 3 | 212 / 317 | 230 / 346 | 4.35% / 4.17% | 8 of 23 |
| 31 | 32 | 2⁵ | 384 / 577 | 410 / 614 | 3.23% / 3.12% | 16 of 31 |
| 37 | 38 | 2 × 19 | 548 / 821 | 578 / 866 | 2.70% / 2.63% | 18 of 37 |
| 41 | 42 | 2 × 3 × 7 | 672 / 1,009 | 706 / 1,058 | 2.44% / 2.38% | 12 of 41 |

Addition modulo any of these p defines a task on the cyclic group of order p. Its Fourier frequency k has period `p / gcd(k, p)`, since a shift by t preserves the frequency exactly when p divides k × t. Every nonzero frequency at a prime modulus has full period. A composite has shorter-period frequencies as well. For instance, k = 8 at p = 24 repeats every three positions. The even composite clocks also contain the real Nyquist mode, with period two.

These are descriptive comparisons at two richnesses and one seed. Each composite is even and one larger than its odd prime neighbor, so parity, number of classes, number of train and held-out pairs, and the model's parameter count change along with factorization.

## Coverage and thresholds

Each count is out of 16 runs. Crossings use saved checkpoints with step ≥ 1, with the required integer number correct based on each split size. Full coverage indicates an observed endpoint at the shared cutoff.

| Target | Train crossed | Held out crossed | Held out initialization only | Full coverage |
| --- | --- | --- | --- | --- |
| 25% | 16 | 0 | 0 | 16 |
| 50% | 16 | 0 | 0 | 16 |
| 75% | 16 | 0 | 0 | 16 |
| 90% | 16 | 0 | 0 | 16 |

| Moduli | γ | Prime τ90 train | Composite τ90 train |
| --- | --- | --- | --- |
| 23 / 24 | 1.25 | 0.64 | 0.64 |
| 23 / 24 | 4.0 | 0.50 | 0.60 |
| 31 / 32 | 1.25 | 0.64 | 0.96 |
| 31 / 32 | 4.0 | 0.70 | 0.80 |
| 37 / 38 | 1.25 | 0.96 | 0.96 |
| 37 / 38 | 4.0 | 0.80 | 0.90 |
| 41 / 42 | 1.25 | 1.28 | 1.28 |
| 41 / 42 | 4.0 | 1.10 | 1.20 |

## Peak and late held-out accuracy

Differences are composite minus prime in percentage points. Peaks exclude initialization and list the first recorded time when tied. The composite had the larger post-update peak in 3 of the eight matched settings. Two runs exceeded their respective uniform-guess benchmarks after an update, modulo 41 (γ = 4.0) and modulo 42 (γ = 4.0). The largest final difference was for 41 and 42 at γ = 4.0, with final held-out accuracies of 4.26% and 3.21%, respectively.

| Moduli | γ | Prime post-update peak (τ) | Composite post-update peak (τ) | Peak difference (pp) | Prime final | Composite final | Final difference (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 23 / 24 | 1.25 | 3.15% (16.96) | 0.87% (18.24) | -2.29 | 0.00% | 0.00% | +0.00 |
| 23 / 24 | 4.0 | 1.58% (0.10) | 2.60% (9.50) | +1.02 | 0.00% | 0.00% | +0.00 |
| 31 / 32 | 1.25 | 1.91% (28.48) | 2.61% (30.40) | +0.70 | 0.52% | 0.49% | -0.03 |
| 31 / 32 | 4.0 | 2.43% (12.90) | 0.98% (13.70) | -1.45 | 0.52% | 0.98% | +0.46 |
| 37 / 38 | 1.25 | 2.31% (90.56) | 1.50% (38.72) | -0.81 | 0.85% | 0.81% | -0.04 |
| 37 / 38 | 4.0 | 2.56% (16.50) | 1.85% (648.28) | -0.71 | 1.22% | 1.73% | +0.51 |
| 41 / 42 | 1.25 | 0.99% (230.40) | 1.89% (96.00) | +0.90 | 0.59% | 0.19% | -0.41 |
| 41 / 42 | 4.0 | 4.66% (648.28) | 3.69% (727.50) | -0.97 | 4.26% | 3.21% | -1.05 |

The late ranges summarize saved observations from τ = 1,000 through 10,000. The IPR values are in the trainer's raw units. IPR can increase while held-out accuracy stays low. Short-cycle and Nyquist modes affect how Fourier concentration compares across clocks.

| Moduli | γ | Prime held out, late | Composite held out, late | Prime IPR, start → end | Composite IPR, start → end |
| --- | --- | --- | --- | --- | --- |
| 23 / 24 | 1.25 | 0.00% | 0.00% | 0.0842 → 0.0880 | 0.0838 → 0.0885 |
| 23 / 24 | 4.0 | 0.00% | 0.00% | 0.0842 → 0.0945 | 0.0838 → 0.0948 |
| 31 / 32 | 1.25 | 0.52% | 0.49% | 0.0623 → 0.0682 | 0.0629 → 0.0686 |
| 31 / 32 | 4.0 | 0.52% | 0.98% | 0.0623 → 0.0816 | 0.0629 → 0.0789 |
| 37 / 38 | 1.25 | 0.85% | 0.81%–1.04% | 0.0518 → 0.0582 | 0.0513 → 0.0602 |
| 37 / 38 | 4.0 | 1.22% | 1.73% | 0.0518 → 0.0682 | 0.0513 → 0.0768 |
| 41 / 42 | 1.25 | 0.50%–0.69% | 0.19%–0.28% | 0.0474 → 0.0563 | 0.0478 → 0.0562 |
| 41 / 42 | 4.0 | 4.26%–4.36% | 3.21%–3.50% | 0.0474 → 0.0765 | 0.0478 → 0.0745 |

## Full trajectories

Solid lines show the archived prime runs. Dashed lines show the new composites. The dotted lines on each held-out panel are the two uniform-guess baselines, and the vertical line marks τ = 1,000. Each row uses one scale across both figures. The held-out accuracy axis is zoomed and includes the initialization point.

![Train, held-out, and Fourier IPR histories for four adjacent modulus pairs at gamma 1.25](figures/pairs-g1.25.png)

![Train, held-out, and Fourier IPR histories for four adjacent modulus pairs at gamma 4.0](figures/pairs-g4.0.png)
