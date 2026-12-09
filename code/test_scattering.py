#!/usr/bin/env python3
"""Test whether the aug model's partial skill on modes 25-31 comes from wave-speed scattering.

For several input bands it builds fresh band-only inputs u0, then solves the PDE with three
wave-speed variants of the SAME u0:
    orig  : the c(x) drawn with u0 (like the dataset)
    const : c(x) = 1 everywhere (no scattering possible)
    other : an independent random c(x)
It then compares, for modes 25-31, the TRUE output with the trained aug models' predictions:
energy share, relative error, and cosine similarity of coefficients.

Usage (from FNO-project/):
  PYTHONWARNINGS=ignore python3 test_scattering.py \
    --module Sweeps_And_Band_only/fno_frequency_dataset_v3.py \
    --trainer Sweeps_And_Band_only/train_fno_frequency_v3_person2.py \
    --ckpt-dir results_standard/final/N4000 --n-samples 40
"""
import argparse
import glob
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

VARIANTS = ["orig", "const", "other"]
TARGET = (25, 31)                       # modes whose prediction we examine
CONDITIONS = [("ctrl 17-24", 17, 24), ("src 17-20", 17, 20),
              ("src 21-24", 21, 24), ("gap 25-31", 25, 31)]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sine_coeffs(fields):
    """Discrete sine coefficients k=1..N-2 of (B, N) fields on x_j=j/(N-1)."""
    n = fields.shape[-1]
    x = np.linspace(0.0, 1.0, n)
    k = np.arange(1, n - 1)[:, None]
    basis = np.sin(k * np.pi * x[None, :])
    return (2.0 / (n - 1)) * fields @ basis.T


def make_samples(g, args, lo, hi, seed):
    """Fine-grid (u0, c, c_other) triples; u0 is band-only on modes lo..hi."""
    rng = np.random.default_rng(seed)
    nf = (args.n_points - 1) * args.refine + 1
    out = []
    for _ in range(args.n_samples):
        _, u0, c = g.generate_one_input(rng=rng, n_points=nf, ku=hi, kc=args.kc,
                                        wave_speed_amplitude=args.amp, k_min=lo)
        _, _, c2 = g.generate_one_input(rng=rng, n_points=nf, ku=hi, kc=args.kc,
                                        wave_speed_amplitude=args.amp, k_min=lo)
        out.append((u0, c, c2))
    return out


def solve_variants(g, samples, args):
    """Solve on the fine grid, subsample to the stored grid. Returns {variant: (X, Y)}."""
    r = args.refine
    acc = {v: ([], []) for v in VARIANTS}
    for u0, c, c2 in samples:
        for v, cc in (("orig", c), ("const", np.ones_like(c)), ("other", c2)):
            y = g.solve_wave(u0, cc, args.T, args.cfl)
            acc[v][0].append(np.stack([u0[::r], cc[::r]]))
            acc[v][1].append(y[::r])
    return {v: (np.array(x, dtype=np.float32), np.array(y, dtype=np.float64))
            for v, (x, y) in acc.items()}


def load_models(trainer, ckpt_dir):
    import torch
    paths = sorted(glob.glob(str(Path(ckpt_dir) / "fno_aug_seed*.pt")))
    if not paths:
        raise SystemExit(f"No fno_aug_seed*.pt checkpoints found in {ckpt_dir}")
    models = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["model_config"]
        m = trainer.MaskedFNO(cfg["n_modes"], cfg["hidden_channels"], cfg["n_layers"],
                              cfg["n_points"], cfg["dirichlet"])
        m.load_state_dict(trainer.clean_state_dict(ck["model_state_dict"]))
        m.eval()
        models.append(m)
    print(f"Loaded {len(models)} aug checkpoints: {[Path(p).name for p in paths]}")
    return models, torch


def predict(models, torch, X, bs=32):
    preds = []
    with torch.no_grad():
        for m in models:
            out = [m(torch.from_numpy(X[i:i + bs])).numpy()[:, 0] for i in range(0, len(X), bs)]
            preds.append(np.concatenate(out).astype(np.float64))
    return np.stack(preds)               # (seeds, N, n)


def band_metrics(T, P, lo, hi):
    """T: (N, M) true coefs; P: (S, N, M) predicted coefs for modes lo..hi."""
    sl = slice(lo - 1, hi)
    total = (T ** 2).sum(1).mean()                       # this variant's total true energy
    e_true = (T[:, sl] ** 2).sum(1).mean() / total
    e_pred = np.array([(p[:, sl] ** 2).sum(1).mean() / total for p in P])
    err, cos = [], []
    for p in P:
        den = (T[:, sl] ** 2).sum()
        err.append(np.sqrt(((p[:, sl] - T[:, sl]) ** 2).sum() / den) if e_true > 1e-6 else np.nan)
        b = np.sqrt((p[:, sl] ** 2).sum() * (T[:, sl] ** 2).sum())
        cos.append((p[:, sl] * T[:, sl]).sum() / b if b > 0 else np.nan)
    return {"true_share": float(e_true), "pred_share_mean": float(e_pred.mean()),
            "pred_share_sd": float(e_pred.std()),
            "err_mean": float(np.nanmean(err)) if not np.all(np.isnan(err)) else None,
            "cos_mean": float(np.nanmean(cos)) if not np.all(np.isnan(cos)) else None}


def per_mode(T, P, lo, hi):
    rows = []
    for k in range(lo, hi + 1):
        t = (T[:, k - 1] ** 2).mean()
        pr = np.mean([(p[:, k - 1] ** 2).mean() for p in P])
        er = np.mean([np.sqrt(((p[:, k - 1] - T[:, k - 1]) ** 2).mean() / t) if t > 0 else np.nan
                      for p in P])
        rows.append((k, t, pr, er))
    return rows


def fm(x, w=8):
    return f"{'n/a':>{w}}" if x is None or not np.isfinite(x) else f"{x:>{w}.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="Sweeps_And_Band_only/fno_frequency_dataset_v3.py")
    ap.add_argument("--trainer", default="Sweeps_And_Band_only/train_fno_frequency_v3_person2.py")
    ap.add_argument("--ckpt-dir", default="results_standard/final/N4000")
    ap.add_argument("--n-samples", type=int, default=40, help="samples per condition (solver is the slow part)")
    ap.add_argument("--n-points", type=int, default=512)
    ap.add_argument("--refine", type=int, default=4)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--kc", type=int, default=2)
    ap.add_argument("--amp", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="scattering_test.json")
    args = ap.parse_args()

    g = load_module(args.module, "gen_mod")
    trainer = load_module(args.trainer, "trainer_mod")
    models, torch = load_models(trainer, args.ckpt_dir)

    lo_t, hi_t = TARGET
    results, ctrl_orig = {}, None
    for ci, (name, lo, hi) in enumerate(CONDITIONS):
        t0 = time.time()
        print(f"\n[{name}] solving {args.n_samples} samples x 3 variants ...", flush=True)
        samples = make_samples(g, args, lo, hi, args.seed + ci)
        data = solve_variants(g, samples, args)
        results[name] = {}
        for v in VARIANTS:
            X, Y = data[v]
            T = sine_coeffs(Y)
            P = sine_coeffs(predict(models, torch, X).reshape(-1, Y.shape[-1])).reshape(
                len(models), len(Y), -1)
            results[name][v] = band_metrics(T, P, lo_t, hi_t)
            if name == "ctrl 17-24" and v == "orig":
                ctrl_orig = per_mode(T, P, lo_t, hi_t)
        print(f"  done in {time.time() - t0:.0f}s", flush=True)

    # ---------------- report ----------------
    print("\n" + "=" * 92)
    print(f"Modes {lo_t}-{hi_t}: TRUE share of output energy vs aug-model PREDICTED share "
          f"(mean over {len(models)} seeds)")
    print("err = ||pred-true||/||true|| in the band (1.0 = predicts nothing useful); "
          "cos = cosine similarity of coefficients")
    print("=" * 92)
    print(f"{'condition':<12}{'c variant':<8}{'true share':>12}{'pred share':>12}{'(sd)':>9}"
          f"{'err':>10}{'cos':>10}")
    for name, _, _ in CONDITIONS:
        for v in VARIANTS:
            m = results[name][v]
            print(f"{name:<12}{v:<8}{m['true_share']:>12.2e}{m['pred_share_mean']:>12.2e}"
                  f"{m['pred_share_sd']:>9.1e}{fm(m['err_mean'], 10)}{fm(m['cos_mean'], 10)}")
        print()

    if ctrl_orig:
        print("Per-mode view, condition 'ctrl 17-24', original c (energy = mean squared coefficient):")
        print(f"{'mode':>5}{'true energy':>14}{'pred energy':>14}{'per-mode err':>14}")
        for k, t, pr, er in ctrl_orig:
            print(f"{k:>5}{t:>14.3e}{pr:>14.3e}{fm(er, 14)}")

    Path(args.out).write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
