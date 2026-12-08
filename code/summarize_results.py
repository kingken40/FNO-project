#!/usr/bin/env python3
"""Collect results/<experiment>/<run>/summary.json into tables and figures.

Expected layout (created by train_all.ps1):
  results/fairness/{paper,long_patience,lr_decay}     task #9 (+ #12 seeds)
  results/nmodes/{m16,m30,m100}                       task #8
  results/cutoff/{K08,K16,K24,K32}                    task #7
  results/lcurve/N<size>                              task #5

Outputs (in --out, default <root>/_summary):
  all_results.csv      one row per (run, train set, test split)
  band_errors.csv      error restricted to sine-mode bands (needs fno_results.npz)
  report.md            Markdown tables, ready to paste into poster text
  fig_*.png            comparison figures (needs matplotlib)

Usage:  python summarize_results.py --root results_standard
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

EXP_ORDER = ["fairness", "augdesign", "nmodes", "cutoff", "lcurve"]
RUN_ORDER = {"fairness": ["paper", "long_patience", "lr_decay"],
             "augdesign": ["low_N", "low_1p5N", "aug_mixed", "aug_additive"]}
COLORS = {"low": "tab:blue", "aug": "tab:red"}
TAG_LABEL = {"low": "trained on low (Ku 1-8)", "aug": "trained on augmented"}


def zero_line(ax, label=None):
    """Dashed line at 1.0 (error of predicting zero), only if it is inside the current y-range."""
    lo, hi = ax.get_ylim()
    if lo < 1.0 < hi:
        ax.axhline(1.0, color="gray", ls="--", lw=1, label=label, zorder=0)


# ----------------------------------------------------------------------------
def load_runs(root: Path):
    runs = []
    for f in sorted(root.glob("*/*/summary.json")):
        runs.append({"exp": f.parent.parent.name, "run": f.parent.name,
                     "dir": f.parent, "s": json.loads(f.read_text())})

    def key(r):
        e = EXP_ORDER.index(r["exp"]) if r["exp"] in EXP_ORDER else len(EXP_ORDER)
        order = RUN_ORDER.get(r["exp"], [])
        i = order.index(r["run"]) if r["run"] in order else len(order)
        return (e, r["exp"], i, r["run"])

    return sorted(runs, key=key)


def num(x, default=None, cast=float):
    try:
        return cast(x)
    except (TypeError, ValueError):
        return default


def run_args(r):
    a = r["s"]["args"]
    return {"n_modes": num(a.get("n_modes"), cast=int), "lr": num(a.get("lr")),
            "patience": num(a.get("patience"), cast=int), "scheduler": a.get("scheduler", "none"),
            "batch_size": num(a.get("batch_size"), cast=int), "epochs": num(a.get("epochs"), cast=int)}


def metric(r, tag, test):
    d = r["s"]["fno"].get(tag, {}).get(test)
    return (d["mean"], d["std"]) if d else (None, None)


def fmt(m, sd):
    return "—" if m is None else f"{m:.4f} ± {sd:.3f}"


# ----------------------------------------------------------------------------
def write_all_results(runs, out):
    with open(out / "all_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "run", "train_set", "n_train", "test", "mean_rel_l2", "std_over_seeds",
                    "n_seeds", "n_modes", "lr", "patience", "scheduler", "mean_epochs_run", "mean_train_minutes"])
        for r in runs:
            s, a = r["s"], run_args(r)
            for tag in s["tags"]:
                info = s["training"].get(tag, [])
                ep = np.mean([i["epochs_run"] for i in info]) if info else ""
                mins = np.mean([i["train_seconds"] for i in info]) / 60 if info else ""
                for t in s["tests"]:
                    m, sd = metric(r, tag, t)
                    n_seeds = len(s["fno"][tag][t]["per_seed"])
                    w.writerow([r["exp"], r["run"], tag, s["n_train_used"].get(tag), t, m, sd, n_seeds,
                                a["n_modes"], a["lr"], a["patience"], a["scheduler"], ep, mins])


def band_error(r, tag, test, lo, hi):
    """sqrt(sum err energy / sum truth energy) over sine modes lo..hi, mean over seeds."""
    f = r["dir"] / "fno_results.npz"
    if not f.exists():
        return None
    with np.load(f) as d:
        ks, kt = f"spec_{tag}_{test}", f"truth_spec_{test}"
        if ks not in d.files or kt not in d.files:
            return None
        spec, truth = d[ks], d[kt]
    hi = min(hi, truth.shape[0])
    t_energy = truth[lo - 1:hi].sum()
    # Skip bands that hold <1% of the true energy: the ratio would be meaningless.
    if t_energy < 0.01 * truth.sum():
        return None
    return float(np.mean(np.sqrt(spec[:, lo - 1:hi].sum(axis=1) / t_energy)))


def write_band_errors(runs, out, bands):
    rows = []
    with open(out / "band_errors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "run", "train_set", "test", "band_lo", "band_hi", "rel_error_in_band"])
        for r in runs:
            for tag in r["s"]["tags"]:
                for t in r["s"]["tests"]:
                    for lo, hi in bands:
                        v = band_error(r, tag, t, lo, hi)
                        if v is not None:
                            w.writerow([r["exp"], r["run"], tag, t, lo, hi, v])
                            rows.append((r["exp"], r["run"], tag, t, lo, hi, v))
    return rows


def write_report(runs, out, focus):
    lines = ["# Results summary", ""]
    cur = None
    for r in runs:
        s = r["s"]
        if r["exp"] != cur:
            cur = r["exp"]
            lines += [f"## Experiment: {cur}", ""]
        a = run_args(r)
        lines += [f"### {r['exp']}/{r['run']}", "",
                  f"n_modes={a['n_modes']}, lr={a['lr']}, patience={a['patience']}, "
                  f"scheduler={a['scheduler']}, n_train={s['n_train_used']}, "
                  f"seeds={len(next(iter(next(iter(s['fno'].values())).values()))['per_seed'])}", ""]
        tests = s["tests"]
        lines += ["| train set | " + " | ".join(f"test_{t}" for t in tests) + " |",
                  "|---|" + "---|" * len(tests)]
        for tag in s["tags"]:
            lines.append(f"| {tag} | " + " | ".join(fmt(*metric(r, tag, t)) for t in tests) + " |")
        for name, vals in s["baselines"].items():
            lines.append(f"| *{name}* | " + " | ".join(f"{vals[t]:.4f}" for t in tests) + " |")
        info_rows = []
        for tag in s["tags"]:
            info = s["training"].get(tag, [])
            if info:
                info_rows.append(f"{tag}: mean epochs {np.mean([i['epochs_run'] for i in info]):.0f}, "
                                 f"mean time {np.mean([i['train_seconds'] for i in info]) / 60:.1f} min/model")
        if info_rows:
            lines += ["", "Training: " + "; ".join(info_rows)]
        lines.append("")

        lo, hi = focus
        focus_tests = [t for t in tests if t in ("high", "band_gap", "band_middle", "band_high")]
        vals = {(tag, t): band_error(r, tag, t, lo, hi) for tag in s["tags"] for t in focus_tests}
        if any(v is not None for v in vals.values()):
            lines += [f"Error restricted to sine modes {lo}-{hi} (relative to the true energy in those modes; "
                      "1.0 = predicting nothing there):", "",
                      "| train set | " + " | ".join(f"test_{t}" for t in focus_tests) + " |",
                      "|---|" + "---|" * len(focus_tests)]
            for tag in s["tags"]:
                lines.append(f"| {tag} | " + " | ".join(
                    "—" if vals[(tag, t)] is None else f"{vals[(tag, t)]:.3f}" for t in focus_tests) + " |")
            lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def grid(plt, n, ncols=3, w=4.6, h=3.6, **kw):
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False, **kw)
    for ax in axs.flat[n:]:
        ax.axis("off")
    return fig, list(axs.flat[:n])


def fig_fairness(plt, runs, out):
    rs = [r for r in runs if r["exp"] == "fairness"]
    if not rs:
        return
    tests = rs[0]["s"]["tests"]
    fig, axes = grid(plt, len(tests), sharey=False)
    x = np.arange(len(rs))
    for ax, t in zip(axes, tests):
        for j, tag in enumerate(("low", "aug")):
            ms = [metric(r, tag, t) for r in rs]
            ax.bar(x + (j - 0.5) * 0.38, [m if m is not None else 0 for m, _ in ms], 0.38,
                   yerr=[sd if sd is not None else 0 for _, sd in ms], color=COLORS[tag],
                   label=TAG_LABEL[tag], capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([r["run"] for r in rs], rotation=15)
        ax.set_title(f"test_{t}")
        ax.set_ylabel("mean relative L2")
        ax.grid(axis="y", alpha=0.3)
        zero_line(ax, "predict zero (1.0)" if ax is axes[0] else None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Training recipe comparison (error bars: std over seeds)")
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.savefig(out / "fig_fairness.png", dpi=170)
    plt.close(fig)


def fig_training_curves(plt, runs, out):
    rs = [r for r in runs if r["exp"] == "fairness" and (r["dir"] / "training_history.json").exists()]
    if not rs:
        return
    fig, axs = plt.subplots(2, len(rs), figsize=(4.6 * len(rs), 6.4), squeeze=False, sharey="row")
    for c, r in enumerate(rs):
        hist = json.loads((r["dir"] / "training_history.json").read_text())
        for row, tag in enumerate(("low", "aug")):
            ax = axs[row][c]
            for key, h in hist.items():
                if key.startswith(tag + "_"):
                    ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], color=COLORS[tag], alpha=0.6, lw=1)
                    ax.plot(h["best_epoch"], h["best_val"], "k*", ms=7)
            ax.set_title(f"{r['run']} — {tag}")
            ax.set_xlabel("epoch")
            ax.set_ylim(0, 1.1)
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel("validation rel. L2")
    fig.suptitle("Validation curves per seed (star = restored best epoch)")
    fig.tight_layout()
    fig.savefig(out / "fig_training_curves.png", dpi=170)
    plt.close(fig)


def fig_lines(plt, runs, out, exp, xfun, xlabel, fname, title, logx=False):
    rs = [r for r in runs if r["exp"] == exp]
    if not rs:
        return
    tests = rs[0]["s"]["tests"]
    fig, axes = grid(plt, len(tests))
    for ax, t in zip(axes, tests):
        for tag in ("low", "aug"):
            pts = []
            for r in rs:
                m, sd = metric(r, tag, t)
                x = xfun(r, tag)
                if m is not None and x is not None:
                    pts.append((x, m, sd))
            if pts:
                pts.sort()
                xs, ms, sds = zip(*pts)
                ax.errorbar(xs, ms, yerr=sds, marker="o", color=COLORS[tag], label=TAG_LABEL[tag], capsize=2)
        if logx:
            ax.set_xscale("log", base=2)
        ax.set_title(f"test_{t}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean relative L2")
        ax.grid(alpha=0.3)
        zero_line(ax, "predict zero (1.0)" if ax is axes[0] else None)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=170)
    plt.close(fig)


def fig_augdesign(plt, runs, out):
    rs = [r for r in runs if r["exp"] == "augdesign"]
    if not rs:
        return
    tests = rs[0]["s"]["tests"]
    fig, axes = grid(plt, len(tests))
    x = np.arange(len(rs))
    for ax, t in zip(axes, tests):
        ms = []
        for r in rs:
            tag = r["s"]["tags"][0]
            ms.append((tag,) + metric(r, tag, t))
        ax.bar(x, [m if m is not None else 0 for _, m, _ in ms],
               yerr=[sd if sd is not None else 0 for _, _, sd in ms],
               color=[COLORS[tag] for tag, _, _ in ms], capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['run']}\n(n={r['s']['n_train_used'][r['s']['tags'][0]]})" for r in rs],
                           rotation=15, fontsize=8)
        ax.set_title(f"test_{t}")
        ax.set_ylabel("mean relative L2")
        ax.grid(axis="y", alpha=0.3)
        zero_line(ax)
    fig.suptitle("Augmentation design, size-matched (blue = low-only, red = augmented)")
    fig.tight_layout()
    fig.savefig(out / "fig_augdesign.png", dpi=170)
    plt.close(fig)


def fig_cutoff(plt, runs, out):
    rs = [r for r in runs if r["exp"] == "cutoff"]
    if not rs:
        return
    pts = []
    for r in rs:
        m = re.search(r"(\d+)", r["run"])
        if m:
            pts.append((int(m.group(1)), r))
    pts.sort(key=lambda p: p[0])
    tests = rs[0]["s"]["tests"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for t in tests:
        xs, ys, es = [], [], []
        for k, r in pts:
            tag = r["s"]["tags"][0]
            m, sd = metric(r, tag, t)
            if m is not None:
                xs.append(k); ys.append(m); es.append(sd)
        ax.errorbar(xs, ys, yerr=es, marker="o", label=f"test_{t}", capsize=2)
    ax.set_xlabel("training cutoff Ku_max (8 = low-only model)")
    ax.set_ylabel("mean relative L2")
    ax.set_title("Effect of the training frequency cutoff")
    ax.grid(alpha=0.3)
    zero_line(ax, "predict zero (1.0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_cutoff.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--bands", default="1-8,9-24,25-31,32-48", help="sine-mode bands for band_errors.csv")
    p.add_argument("--focus-band", default="25-48", help="band shown in report.md")
    args = p.parse_args()

    out = args.out or args.root / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"No */*/summary.json found under {args.root}")
    print(f"Found {len(runs)} runs: " + ", ".join(f"{r['exp']}/{r['run']}" for r in runs))

    parse = lambda s: [tuple(int(v) for v in b.split("-")) for b in s.split(",")]
    write_all_results(runs, out)
    write_band_errors(runs, out, parse(args.bands))
    write_report(runs, out, parse(args.focus_band)[0])
    print(f"Wrote {out / 'all_results.csv'}, band_errors.csv, report.md")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures.")
        return
    fig_fairness(plt, runs, out)
    fig_training_curves(plt, runs, out)
    fig_lines(plt, runs, out, "nmodes", lambda r, tag: run_args(r)["n_modes"], "n_modes (neuralop setting)",
              "fig_nmodes.png", "Effect of retained Fourier modes")
    fig_augdesign(plt, runs, out)
    fig_cutoff(plt, runs, out)
    fig_lines(plt, runs, out, "lcurve", lambda r, tag: r["s"]["n_train_used"].get(tag),
              "training samples", "fig_lcurve.png", "Learning curves", logx=True)
    print("Wrote figures:", ", ".join(sorted(f.name for f in out.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
