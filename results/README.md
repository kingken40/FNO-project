# Results

Final results of the standard run (18 training runs).

- `report.md` - every result table: mean relative L2 error (mean +/- std over seeds) per
  training set and test split, the reference baselines, and the error restricted to modes 25-48.
  Run names: `fairness/*` (training recipes, 3 seeds), `augdesign/*` (augmentation design),
  `nmodes/*` (retained Fourier modes), `cutoff/*` (training cutoff), `lcurve/*` (training-set size).
- `fig_fairness.png` - training recipes, low-only vs augmented model, per test set
- `fig_training_curves.png` - validation curves per seed for each recipe
- `fig_augdesign.png` - augmentation design with size-matched controls
- `fig_nmodes.png` - effect of the number of retained Fourier modes
- `fig_cutoff.png` - effect of the training frequency cutoff
- `fig_lcurve.png` - learning curves (training-set size)

In the tables, `test_band_ctrl` is the control band (modes 17-24), `test_band_gap` the middle
band (25-31) and `test_band_high` the high band (32-48).

To regenerate: `python code/run_experiments.py all`, then copy `report.md` and `fig_*.png` from
`results/standard/_summary/` here. Per-run `summary.json` / `training_history.json` files are
written to `results/<label>/<experiment>/<run>/`; model checkpoints (`*.pt`) are git-ignored.
