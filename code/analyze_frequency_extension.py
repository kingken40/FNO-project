#!/usr/bin/env python3
"""Person 3 analysis: baselines/oracles, band errors, error by Ku, spectra, band-only validation.

Reads the layout written by train_all.ps1: <root>/<experiment>/<run>/{summary.json,fno_results.npz}.

Usage:
  python3 analyze_person3.py --root results_standard --focus final/N4000 \
      --data data_standard/base/frequency_extension_dataset.npz --out analysis_p3_final
"""
import argparse
import json
from pathlib import Path
import numpy as np

BANDS = [(1, 8), (9, 24), (25, 31), (32, 48)]
COL = {"low": "tab:blue", "aug": "tab:red"}
TIE = 0.01   # |model - baseline| within this is reported as a tie


def tc(tag):
    """Color for a training tag; safe default for unexpected tags."""
    return COL.get(tag, "tab:green")


def load_run(root, name):
    d = root / name
    s = json.loads((d / "summary.json").read_text())
    r = np.load(d / "fno_results.npz")
    return s, r


def n_seeds_of(s, tag, t):
    return max(1, len(s["fno"][tag][t].get("per_seed", [])))


def predicted_silent_above(ku, k_train):
    """Rough error of a predictor that is exact up to mode k_train and silent above.

    Assumes equal-variance coefficients on modes 1..Ku and ignores scattering by c(x).
    """
    ku = np.asarray(ku, dtype=float)
    return np.sqrt(np.maximum(ku - k_train, 0.0) / ku)


def band_stats(spec, truth, lo, hi):
    """(mean, std over seeds) of sqrt(err energy / truth energy) in sine modes lo..hi.

    Mean matches summarize_results.py's band_error, so numbers agree with report.md.
    """
    hi = min(hi, len(truth))
    te = truth[lo - 1:hi].sum()
    if te < 0.01 * truth.sum():          # band holds <1% of the true energy: meaningless
        return None
    if spec.ndim == 1:
        spec = spec[None]
    per = np.sqrt(spec[:, lo - 1:hi].sum(1) / te)
    return float(per.mean()), float(per.std())


def band_err(spec, truth, lo, hi):
    st = band_stats(spec, truth, lo, hi)
    return None if st is None else st[0]


def boot_ci(v, n=2000, seed=0):
    """95% bootstrap CI of the mean (over test samples); seeded so results are reproducible."""
    rg = np.random.default_rng(seed)
    m = [rg.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fmt_ms(st):
    """Format a (mean, std) pair; omit the std when it is zero (single seed)."""
    if st is None:
        return "—"
    m, sd = st
    return f"{m:.3f}" if sd == 0.0 else f"{m:.3f} ± {sd:.3f}"


def baseline_table(s):
    tests, tags = s["tests"], s["tags"]
    L = ["| | " + " | ".join(f"test_{t}" for t in tests) + " |",
         "|---|" + "---|" * len(tests)]
    for name, vals in s["baselines"].items():
        L.append(f"| *{name}* | " + " | ".join(f"{vals[t]:.3f}" for t in tests) + " |")
    for tag in tags:
        cells = []
        for t in tests:
            d = s["fno"][tag][t]
            n = n_seeds_of(s, tag, t)
            cells.append(f"{d['mean']:.3f} ± {d['std']:.3f}" if n > 1
                         else f"{d['mean']:.3f} (1 seed)")
        L.append(f"| **FNO {tag}** | " + " | ".join(cells) + " |")
    ref = s["baselines"].get("reflect_-u0(1-x)") or s["baselines"].get("reflect")
    if ref:
        for tag in tags:
            worse = [t for t in tests if s["fno"][tag][t]["mean"] > ref[t] + TIE]
            tied = [t for t in tests if abs(s["fno"][tag][t]["mean"] - ref[t]) <= TIE]
            better = [t for t in tests if s["fno"][tag][t]["mean"] < ref[t] - TIE]
            L.append(f"\nFNO {tag} vs reflect baseline (tolerance ±{TIE}): "
                     f"better on [{', '.join(better) or 'none'}]; "
                     f"tied on [{', '.join(tied) or 'none'}]; "
                     f"worse on [{', '.join(worse) or 'none'}]")
    return "\n".join(L)


def band_table(s, r):
    tests, tags = s["tests"], s["tags"]
    out = []
    for t in tests:
        tk = f"truth_spec_{t}"
        if tk not in r.files:
            out.append(f"\n**test_{t}**: skipped (no truth_spec)")
            continue
        truth = r[tk]
        share = ", ".join(
            f"{lo}-{hi}: {truth[lo-1:min(hi, len(truth))].sum()/truth.sum():.1%}"
            for lo, hi in BANDS)
        out.append(f"\n**test_{t}** (true-energy share: {share})\n")
        out.append("| model | " + " | ".join(f"modes {lo}-{hi}" for lo, hi in BANDS) + " |")
        out.append("|---|" + "---|" * len(BANDS))
        for tag in tags:
            sk = f"spec_{tag}_{t}"
            if sk not in r.files:
                out.append(f"| {tag} | " + " | ".join("—" for _ in BANDS) + " |")
                continue
            spec = r[sk]
            out.append(f"| {tag} | " + " | ".join(
                fmt_ms(band_stats(spec, truth, lo, hi)) for lo, hi in BANDS) + " |")
    return "\n".join(out)


def ku_table(s, r, k_train, width=4):
    out = []
    for t in ("mid", "high"):
        ku_key = f"Ku_test_{t}"
        if ku_key not in r.files:
            out.append(f"\n**test_{t}**: skipped (no {ku_key} in fno_results.npz)")
            continue
        missing = [g for g in s["tags"] if f"err_{g}_{t}" not in r.files]
        if missing:
            out.append(f"\n**test_{t}**: skipped (no per-sample err arrays for tags: "
                       f"{', '.join(missing)})")
            continue
        ku = r[ku_key]
        e2_by_tag, bad = {}, False
        for g in s["tags"]:
            e2 = r[f"err_{g}_{t}"]
            if e2.ndim == 1:
                e2 = e2[None]
            if e2.shape[1] != ku.shape[0]:
                out.append(f"\n**test_{t}**: skipped (shape mismatch "
                           f"err_{g}_{t}={e2.shape} vs Ku_test_{t}={ku.shape})")
                bad = True
                break
            e2_by_tag[g] = e2
        if bad:
            continue
        multi = any(e2.shape[0] > 1 for e2 in e2_by_tag.values())
        out.append(f"\n**test_{t}: mean rel. L2 by Ku bin** "
                   f"(95% bootstrap CI over test samples only"
                   f"{'; (sd) = spread of the bin mean across training seeds' if multi else '; single seed, no training-seed spread'})\n")
        head = "| Ku | n | " + " | ".join(s["tags"])
        sep = "|---|---|" + "---|" * len(s["tags"])
        if t == "high":
            head += f" | predicted (exact ≤{k_train}, silent above)"
            sep += "---|"
        out.append(head + " |")
        out.append(sep)
        edges = np.arange(ku.min(), ku.max() + width, width)
        for lo in edges:
            m = (ku >= lo) & (ku < lo + width)
            if m.sum() < 5:
                continue
            kmin, kmax = int(ku[m].min()), int(ku[m].max())
            label = f"{kmin}" if kmin == kmax else f"{kmin}-{kmax}"
            cells = []
            for g in s["tags"]:
                e2 = e2_by_tag[g]
                e = e2.mean(0)[m]
                ci = boot_ci(e, seed=int(lo) + 7)
                cell = f"{e.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
                if e2.shape[0] > 1:
                    cell += f" (sd {e2[:, m].mean(1).std():.3f})"
                cells.append(cell)
            row = f"| {label} | {int(m.sum())} | " + " | ".join(cells)
            if t == "high":
                row += f" | {predicted_silent_above(ku[m], k_train).mean():.3f}"
            out.append(row + " |")
    return "\n".join(out)


def cross_run_table(root):
    rows = ["| run | model | test_low | test_mid | test_high | band_ctrl | band_gap | "
            "band_high | modes 25-48 err (band_high) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(root.glob("*/*/summary.json")):
        s = json.loads(f.read_text())
        npz = f.parent / "fno_results.npz"
        r = np.load(npz) if npz.exists() else None
        for tag in s["tags"]:
            def g(t, _s=s, _tag=tag):
                return _s["fno"][_tag].get(t, {}).get("mean")
            be = None
            if r is not None and "truth_spec_band_high" in r.files \
                    and f"spec_{tag}_band_high" in r.files:
                be = band_err(r[f"spec_{tag}_band_high"], r["truth_spec_band_high"], 25, 48)
            rows.append(f"| {f.parent.parent.name}/{f.parent.name} | {tag} | "
                        + " | ".join(fmt(g(t)) for t in
                                    ("low", "mid", "high", "band_ctrl", "band_gap", "band_high"))
                        + f" | {fmt(be)} |")
    return "\n".join(rows)


def validate_bands(data_path):
    """Fraction of u0 energy outside the intended band, for every band-only split.

    Works for both v3 (band_ctrl/band_gap/band_high) and v4 (band_control/
    band_middle/band_high) naming, because it iterates over the keys present.
    """
    d = np.load(data_path, allow_pickle=False)
    out = ["| split | band | n | median out-of-band energy | worst sample |",
           "|---|---|---|---|---|"]
    for key in d.files:
        if not key.startswith("X_test_band"):
            continue
        name = key[2:]                       # "test_band_ctrl" etc.
        kmin_key, ku_key = f"Kmin_{name}", f"Ku_{name}"
        if kmin_key not in d.files or ku_key not in d.files:
            out.append(f"| {name} | (missing Kmin/Ku) | {d[key].shape[0]} | — | — |")
            continue
        X = d[key][:, 0].astype(np.float64)   # channel 0 = u0
        lo, hi = int(d[kmin_key][0]), int(d[ku_key][0])
        n = X.shape[-1]
        x = np.linspace(0, 1, n)
        k = np.arange(1, n - 1)[:, None]
        c = (2.0 / (n - 1)) * X @ np.sin(k * np.pi * x[None]).T
        e = c ** 2
        frac = 1 - e[:, lo - 1:hi].sum(1) / e.sum(1)
        out.append(f"| {name} | {lo}-{hi} | {len(X)} | "
                   f"{np.median(frac):.2e} | {frac.max():.2e} |")
    return "\n".join(out)


def make_figures(root, focus, s, r, out, k_train):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipping figures")
        return
    tests, tags = s["tests"], s["tags"]

    # ----- Fig 1: models vs baselines/oracles -----
    series = [(n, [v[t] for t in tests], None) for n, v in s["baselines"].items()]
    series += [(f"FNO {g}", [s["fno"][g][t]["mean"] for t in tests], tc(g)) for g in tags]
    fig, ax = plt.subplots(figsize=(1.8 * len(tests) + 4, 4.6))
    w = 0.8 / len(series)
    for i, (n, v, c) in enumerate(series):
        color = c if c is not None else str(0.35 + 0.08 * i)   # baselines: gray shades
        ax.bar(np.arange(len(tests)) + i * w, v, w, label=n, color=color)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xticks(np.arange(len(tests)) + (len(series) - 1) * w / 2)   # center of each group
    ax.set_xticklabels([f"test_{t}" for t in tests], rotation=15)
    ax.set_ylabel("mean relative L2")
    ax.set_title(f"Models vs baselines ({focus})")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_baselines.png", dpi=170)
    plt.close(fig)

    # ----- Fig 2: annotated spectral error with true energy -----
    n_modes = (s.get("args") or {}).get("n_modes", 16)
    try:
        n_modes = int(n_modes)
    except (TypeError, ValueError):
        n_modes = 16
    cut = 2 * (n_modes // 2)   # neuralop keeps n_modes//2+1 rFFT modes -> sine k <= n_modes

    show = [t for t in tests if t != "low" and f"truth_spec_{t}" in r.files]
    if show:
        ncols = min(3, len(show))
        nrows = (len(show) + ncols - 1) // ncols
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows),
                                sharey=True, squeeze=False)
        for a in axs.flat[len(show):]:
            a.axis("off")
        for a, t in zip(axs.flat, show):
            truth = r[f"truth_spec_{t}"]
            k = np.arange(1, len(truth) + 1)
            a.loglog(k, truth, "k--", lw=1, label="true energy")
            for g in tags:
                sk = f"spec_{g}_{t}"
                if sk not in r.files:
                    continue
                sp = r[sk]
                if sp.ndim == 2:
                    sp = sp.mean(0)
                a.loglog(k, sp, color=tc(g), label=f"err {g}")
            a.axvline(8, color="tab:blue", ls=":", lw=1)
            a.axvline(k_train, color="tab:red", ls=":", lw=1)
            a.axvline(cut, color="gray", ls="-.", lw=1, label=f"FNO k<={cut}")
            a.set_title(f"test_{t}")
            a.set_xlabel("sine mode k")
            a.grid(alpha=0.3)
        axs.flat[0].legend(fontsize=7)
        axs.flat[0].set_ylabel("mean squared coefficient")
        fig.suptitle(f"Dotted: training cutoffs 8/{k_train}; dash-dot: FNO representable cutoff")
        fig.tight_layout()
        fig.savefig(out / "fig_spectra.png", dpi=170)
        plt.close(fig)
    else:
        print("skipping fig_spectra (no truth_spec arrays)")

    # ----- Fig 3: error vs Ku (with predicted curve and seed band) -----
    have_err = all(f"err_{g}_{t}" in r.files and f"Ku_test_{t}" in r.files
                   for g in tags for t in ("mid", "high"))
    if have_err:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for a, t in zip(axs, ("mid", "high")):
            ku = r[f"Ku_test_{t}"]
            xs = np.unique(ku)
            for g in tags:
                e2 = r[f"err_{g}_{t}"]
                if e2.ndim == 1:
                    e2 = e2[None]
                if e2.shape[1] != ku.shape[0]:
                    print(f"  shape mismatch err_{g}_{t}={e2.shape} vs Ku_test_{t}={ku.shape}; skipping")
                    continue
                per_seed = np.array([[e2[i][ku == v].mean() for v in xs]
                                     for i in range(e2.shape[0])])
                a.plot(xs, per_seed.mean(0), "o-", color=tc(g), label=g, ms=3)
                if per_seed.shape[0] > 1:
                    a.fill_between(xs, per_seed.min(0), per_seed.max(0),
                                   color=tc(g), alpha=0.2, linewidth=0)
            if t == "high":
                a.plot(xs, predicted_silent_above(xs, k_train), "k--",
                       label=f"sqrt((Ku-{k_train})/Ku)")
            a.axhline(1.0, color="gray", ls="--", lw=0.8)
            a.set_title(f"test_{t}")
            a.set_xlabel("Ku")
            a.set_ylabel("mean rel. L2")
            a.legend()
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_error_vs_Ku.png", dpi=170)
        plt.close(fig)
    else:
        print("skipping fig_error_vs_Ku (no per-sample err / Ku arrays)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results_standard"))
    ap.add_argument("--focus", default="lcurve/N4000",
                    help="experiment/run to analyse in detail")
    ap.add_argument("--data", type=Path, default=None,
                    help="base dataset NPZ (for band-only validation)")
    ap.add_argument("--k-train", type=int, default=24,
                    help="augmented training cutoff used for the predicted curve")
    ap.add_argument("--out", type=Path, default=Path("analysis_p3"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    s, r = load_run(a.root, a.focus)
    md = [
        f"# Person 3 analysis: {a.focus}", "",
        "## Baselines and oracles (mean rel. L2)", "", baseline_table(s), "",
        "## Band-restricted error",
        "(1.0 = predicts nothing in the band; ± is spread across training seeds)", "",
        band_table(s, r), "",
        "## Error by Ku bin", ku_table(s, r, a.k_train), "",
        "## All runs", "", cross_run_table(a.root),
    ]
    if a.data:
        md += ["", "## Band-only input validation (fraction of u0 energy outside the band)",
               "", validate_bands(a.data)]
    (a.out / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    make_figures(a.root, a.focus, s, r, a.out, a.k_train)
    print(f"Wrote {a.out}/analysis.md and figures")


if __name__ == "__main__":
    main()