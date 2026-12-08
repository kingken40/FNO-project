# Does training on moderately high frequencies help neural operators generalize?

A small reproduction-and-extension study of *"Frequency Bias and OOD Generalization in Neural
Operators under a Variable-Coefficient Wave Equation"* (Xie & Luo, 2026). We train Fourier
Neural Operators (FNOs) to predict wave solutions, then ask: **if the training data is extended
from low frequencies to moderately high frequencies, does the FNO do better on
high-frequency inputs it has never seen?**

## The paper

Xie & Luo study how neural operators behave when the test inputs differ from the training
inputs. On a 1D variable-coefficient wave equation (`u_tt = d_x(c(x)^2 u_x)`), they train an
FNO and a DeepONet to map an initial displacement `u0(x)` and a wave-speed field `c(x)` to the
solution at a fixed time, then test under two shifts: higher input *frequency* and rougher
*coefficient* fields. Their main finding is that the FNO is very accurate in distribution
(relative L2 error about 0.2) but degrades sharply on unseen high frequencies (about 1.36),
while DeepONet degrades more gently. They argue this reflects the FNO's spectral
representation and show that retaining more Fourier modes does not fix it.

## What we reproduce and extend

- **Result we reproduce:** the paper's central observation that an FNO trained only on
  low-frequency inputs degrades sharply on higher-frequency inputs. Our setup shows the same
  pattern (error above 1.0, i.e. worse than predicting zero).
- **Our extension:** train a second FNO on data that also contains moderately high frequencies,
  and compare both on shared low / mid / high-frequency test sets and on band-only tests that
  isolate specific frequency ranges.
- **Not covered:** DeepONet and the coefficient-smoothness shift.

## Repository layout

```
README.md
requirements.txt
LICENSE
code/
  run_experiments.py              one-command runner: generate data -> train -> summarize
  fno_frequency_dataset_v5.py     data generator (PDE solver + dataset splits)
  train_fno.py                    FNO training and evaluation
  summarize_results.py            tables (Markdown/CSV) and figures from all runs
  check_solver_accuracy.py        solver convergence check
  tools/                          band-only data validation and example plots
data/                             generated datasets (not committed; see data/README.md)
results/                          final tables and figures
poster/                           poster (PDF)
report/                           report (PDF)
```

## Implementation details

**Model.** The FNO from the [neuraloperator](https://github.com/neuraloperator/neuraloperator)
library (v2.0.0): a lifting network to 64 channels, 4 Fourier layers, and a projection to the
output, with the library's grid-coordinate input channel. Each Fourier layer keeps the lowest
`n_modes` Fourier modes (note: in this library, `n_modes=16` retains 9 FFT modes, about 8
cycles) and adds a pointwise path. The output is multiplied by a mask that forces zero
boundary values. The library's block is somewhat richer than the paper's formula (extra channel
MLPs). Parameters: about 0.20M (`n_modes=16`).

**Data.** Synthetic, from a conservative finite-difference leapfrog solver on `x in [0, 1]`
with zero boundary values and zero initial velocity (T = 1, 256 grid points, solver run on a
4x finer grid and subsampled, CFL 0.8). Initial conditions are `u0 = sum_{k<=Ku} a_k sin(k pi x)`;
wave speeds are `c = 1 + sum_{k<=2} b_k sin(2 pi k x + phi_k)` with `c` in [0.85, 1.15].
- *Low-only training:* `Ku` in 1-8.
- *Augmented training:* adds moderately high frequencies (`Ku` up to 24), in two designs:
  **additive** (all low samples plus extras) and **mixed** (same size, `Ku` uniform over 1-24).
  The main experiments use the mixed design; the additive one is compared separately.
- *Tests:* low (`Ku` 1-8), mid (9-24), high (32-48), plus **band-only** tests that contain
  only modes 17-24, 25-31 or 32-48.

**Experiments.** Training-recipe comparison (paper recipe vs longer patience vs learning-rate
decay), augmentation design (with size-matched controls), retained modes (16 / 30 / 100),
training-cutoff sweep (`Ku` max 8 / 16 / 24 / 32), and a dataset-size learning curve.

**Metrics.** Mean per-sample relative L2 error (also the training loss), mean +/- std over
seeds; error per sine mode; error restricted to the high modes; and reference scores: a
zero predictor, the closed-form guess `-u0(1-x)`, and a "perfect up to mode K, nothing above"
oracle.

**Tools.** Python, NumPy, PyTorch, neuraloperator 2.0.0, Matplotlib.

**Changes from the paper.** The paper does not publish its frequency cutoffs, coefficient
distributions, sample counts or terminal time, so those are our own choices. We use a finer
solver grid (the high-frequency targets were mostly numerical error on a plain 128-point
grid), a different FNO implementation, and several seeds.

## How to reproduce

**Dependencies:** Python 3.9+ and `pip install -r requirements.txt` (a GPU is recommended).

```bash
# 1. quick end-to-end check on tiny data (about 3 minutes on a CPU)
python code/run_experiments.py all --profile smoke

# 2. full experiments (hours; resumable - re-run the same command after an interruption)
python code/run_experiments.py all

# useful options
python code/run_experiments.py all --only fairness,augdesign   # run some experiments
python code/run_experiments.py all --dry-run                   # print commands only
```

Datasets go to `data/`, per-run results and checkpoints to `results/<profile>/`, logs to
`logs/`, and tables and figures to `results/<profile>/_summary/`. The same runner works on
Windows, macOS and Linux.

**Compute:** data generation takes roughly 20-60 ms per sample. In our run all 18 training
runs took about 3 hours of training in total (roughly 1-9 minutes per model) on *[hardware]*.
For longer training in a separate results folder use
`python code/run_experiments.py all --epochs 400 --label long400`.

*Reproducibility note:* the band-only test sets are drawn with a different random stream than
in our original run (same distribution), so their numbers may differ slightly from the table
below; the training data and the low/mid/high test sets are identical.

## Results compared with the paper

Mean relative L2 error of the FNO (lower is better; mean +/- std over 3 seeds, 1,000 training
samples, the paper's training recipe). Paper values are from its Table 2 (16 retained modes,
128 grid points). The setups differ (grid, data distributions, FNO implementation), so compare
only the pattern. A score of 1.0 is what predicting zero would get.

| Test set | Paper (FNO) | Ours: trained on low only | Ours: trained on augmented | Closed-form guess |
|---|---|---|---|---|
| In-distribution (`Ku` 1-8) | 0.199 | 0.142 +/- 0.003 | 0.133 +/- 0.026 | 0.101 |
| Mid frequency (`Ku` 9-24) | - | 0.987 +/- 0.051 | 0.360 +/- 0.060 | 0.305 |
| High-frequency OOD (`Ku` 32-48) | 1.356 | 1.168 +/- 0.051 | 0.774 +/- 0.033 | 0.653 |
| Band-only, modes 32-48 | - | 1.187 +/- 0.017 | 1.013 +/- 0.007 | 0.994 |

*Closed-form guess:* `-u0(1-x)`, the exact answer for a constant wave speed.

What we found (full tables and figures in [`results/`](results/)):

- **Same failure as the paper.** Trained only on low frequencies, the FNO is accurate in
  distribution but worse than predicting zero outside its range (1.17 on the high-frequency
  set; 1.36 in the paper).
- **Augmentation helps inside the extended range, not beyond it.** Mid-frequency error falls
  from 0.99 to 0.36 (0.03 with 4,000 samples), but error on the modes above the training range
  stays at about 1.0 for every model (the lowest, 0.94, is the cutoff-32 model on modes 25-31,
  which it partly saw in training). On the high-frequency set, a model that is perfect up to
  mode 24 and silent above would score 0.61; our augmented model scores 0.77 with 1,000
  samples and 0.63 with 4,000, so its gain is in-range content, not extrapolation.
- **Cutoff sweep.** Raising the training cutoff from 8 to 16, 24, 32 lowers the
  high-frequency-set error 1.19 -> 0.91 -> 0.79 -> 0.73, but only for frequencies inside the
  training range.
- **More Fourier modes do not help**, as in the paper: for the augmented model, the
  high-frequency-set error rises 0.79 -> 1.09 -> 1.12 for 16 -> 30 -> 100 retained modes.
- **Mixed beats additive** augmentation at equal size (1,500 samples: mid-frequency error 0.09
  vs 0.44), and a low-only model with 1,500 samples barely improves (0.98), so it is not just
  more data.
- **Training recipe** (patience, learning-rate decay) does not change the conclusions.

![Error versus training cutoff: it falls for frequencies inside the training range, not beyond it.](results/fig_cutoff.png)

*Training-cutoff sweep (1,000 samples, 2 seeds): lines show each test set; 8 = low-only model.*

![Learning curves: more data helps in-range accuracy much more than out-of-range accuracy.](results/fig_lcurve.png)

*Learning curves (1 seed): the augmented model improves sharply between 1,000 and 2,000 samples.*

**Caveats.** At 1,000 samples the FNO does not beat the closed-form guess even in distribution
(0.14 vs 0.10); it does at 4,000 samples (0.02). The learning curve uses a single seed, and
several runs reached the 100-epoch limit, some with validation error still falling, so
longer training may improve the numbers. The sweeps (modes, cutoff, augmentation design) use
learning-rate decay, which freezes the augmented models on a validation plateau (about 0.30)
that some paper-recipe seeds escape (about 0.21) after 60-100 epochs (see
`results/fig_training_curves.png`), so those sweep numbers are probably conservative. DeepONet and the smoothness shift are not covered.

## Conclusion

Training on moderately high frequencies repairs the FNO inside the extended range and reduces
its confidently wrong predictions just above it, but we found no evidence that it improves
accuracy on frequencies beyond the training data: the apparent gain on the high-frequency test
set comes from its lower-frequency content. As in the paper, retaining more Fourier modes does
not help and made out-of-range predictions worse. Open questions are longer training, more
seeds for the learning curve, and whether a different architecture (the paper's DeepONet)
behaves differently.

## References

1. R. Xie and A. Luo. *Frequency Bias and OOD Generalization in Neural Operators under a
   Variable-Coefficient Wave Equation.* arXiv:2605.12997, 2026.
2. Z. Li et al. *Fourier Neural Operator for Parametric Partial Differential Equations.* ICLR, 2021.
3. L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis. *Learning nonlinear operators via DeepONet
   based on the universal approximation theorem of operators.* Nature Machine Intelligence 3(3), 2021.
4. N. Kovachki et al. *Neural Operator: Learning Maps Between Function Spaces with Applications
   to PDEs.* JMLR 24(89), 2023.
5. J. Kossaifi et al. *A Library for Learning Neural Operators.* arXiv:2412.10354, 2024.

## Acknowledgements

Course project for **[course name, instructor, term, institution]**. Thanks to the authors of
the original paper, and to **[teammate names and roles]**.
[Optional, per your course's policy: code and documentation were developed with assistance
from Claude (Anthropic); all results were generated and checked by the team.]

## License

MIT - see [LICENSE](LICENSE).
