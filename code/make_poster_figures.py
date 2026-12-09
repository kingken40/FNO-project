#!/usr/bin/env python3
"""Generate poster Figures 3, 6, 7, and 8 in one run."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
})


def make_fig3():
    labels = [
        "Low\n(1–8)",
        "Mid\n(9–24)",
        "Mixed High\n(32–48)",
        "Band Ctrl\n(17–24)",
        "Band Gap\n(25–31)",
        "Band High\n(32–48)",
    ]
    low_means = np.array([0.017, 0.749, 1.032, 1.128, 1.096, 1.154])
    low_stds = np.array([0.001, 0.015, 0.005, 0.004, 0.004, 0.006])
    aug_means = np.array([0.014, 0.026, 0.631, 0.133, 0.995, 1.045])
    aug_stds = np.array([0.000, 0.001, 0.008, 0.008, 0.020, 0.009])

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    ax.bar(
        x - width / 2, low_means, width,
        yerr=low_stds, capsize=3,
        label="FNO Low (trained on 1–8)",
        color="#2b6cb0", error_kw={"elinewidth": 1.2, "ecolor": "#1a365d"}
    )
    ax.bar(
        x + width / 2, aug_means, width,
        yerr=aug_stds, capsize=3,
        label="FNO Aug (trained on 1–24)",
        color="#c53030", error_kw={"elinewidth": 1.2, "ecolor": "#742a2a"}
    )
    ax.axhline(1.0, color="#2d3748", linestyle="--", linewidth=1.3, zorder=2, label="Zero predictor (1.000)")

    ax.annotate(
        "0.749 → 0.026\n(in-range gain)",
        xy=(1 + width / 2, 0.026), xytext=(1.0, 0.42),
        ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#742a2a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#feb2b2", lw=1),
        arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )
    ax.annotate(
        "Aug: 0.631\nOracle ≤24: 0.609",
        xy=(2 + width / 2, 0.631), xytext=(2.35, 0.80),
        ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1a202c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#edf2f7", edgecolor="#a0aec0", lw=1),
        arrowprops=dict(arrowstyle="->", color="#2d3748", lw=1.2),
    )

    ax.set_ylabel("Mean Relative L2 Error (lower is better)")
    ax.set_title("Baseline Comparison Across Frequency Regimes (N = 4,000, 3 Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.32)
    ax.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#e2e8f0")

    plt.tight_layout()
    plt.savefig("poster_fig3_baselines.png", dpi=300)
    plt.close(fig)
    print("Saved poster_fig3_baselines.png")


def make_fig6(data):
    conditions = ["ctrl 17-24", "src 17-20", "src 21-24", "gap 25-31"]
    cond_labels = ["Ctrl\n(17–24)", "Src\n(17–20)", "Src\n(21–24)", "Gap\n(25–31)"]
    variants = ["orig", "const", "other"]
    var_names = {
        "orig": "Varying c(x) (orig)",
        "const": "Constant c(x) = 1",
        "other": "Other random c(x)",
    }
    panel_a_colors = {
        "orig": "#3b429f",   # indigo
        "const": "#cbd5e0",  # light slate
        "other": "#e06d53",  # warm coral
    }

    x = np.arange(len(conditions))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=300)

    # Panel A: True energy share in modes 25-31 for fixed u0 across c(x) variants
    floor = 1e-12
    for idx, v in enumerate(variants):
        shares = [max(data[c][v]["true_share"], floor) for c in conditions]
        ax1.bar(
            x + (idx - 1) * w, shares, w,
            label=var_names[v], color=panel_a_colors[v],
            edgecolor="#4a5568" if v == "const" else "none",
            linewidth=0.6 if v == "const" else 0,
        )

    for idx in range(3):
        ax1.text(
            x[idx], 2.5e-12, "~0",
            ha="center", va="bottom", fontsize=8, color="#4a5568", fontweight="bold"
        )

    ax1.set_yscale("log")
    ax1.set_ylim(1e-12, 2e1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels)
    ax1.set_ylabel("True Output Energy Share (Modes 25–31)")
    ax1.set_title("A. Fixed u0: Scattering Needs Varying c(x)", pad=26)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#e2e8f0"
    )

    # Panel B: FNO Aug relative error on modes 25-31 (orig vs other)
    orig_errs = [
        data[c]["orig"]["err_mean"] if data[c]["orig"]["err_mean"] is not None else np.nan
        for c in conditions
    ]
    other_errs = [
        data[c]["other"]["err_mean"] if data[c]["other"]["err_mean"] is not None else np.nan
        for c in conditions
    ]

    ax2.bar(x - 0.17, orig_errs, 0.34, label="FNO Aug err (orig c)", color="#6b46c1")
    ax2.bar(x + 0.17, other_errs, 0.34, label="FNO Aug err (other c)", color="#d69e2e")
    ax2.axhline(1.0, color="#1a202c", linestyle="--", linewidth=1.2, label="Zero error (1.0)")

    ax2.set_ylim(0, 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_labels)
    ax2.set_ylabel("FNO Aug Relative Error (Modes 25–31)")
    ax2.set_title("B. Model Tracks c(x) Coupling From Lower Modes", pad=26)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(pad=1.4)
    plt.savefig("poster_fig6_scattering.png", dpi=300)
    plt.close(fig)
    print("Saved poster_fig6_scattering.png")


def make_fig7():
    n_vals = np.array([500, 1000, 2000, 4000])
    x = np.arange(len(n_vals))

    aug_low = np.array([0.153, 0.121, 0.033, 0.019])
    aug_mid = np.array([0.442, 0.394, 0.057, 0.033])
    aug_high = np.array([0.814, 0.792, 0.643, 0.629])
    aug_band_high = np.array([1.013, 1.008, 1.026, 1.043])

    low_mid = np.array([1.001, 1.060, 0.911, 0.758])
    low_band_high = np.array([1.169, 1.210, 1.174, 1.160])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=300)

    ax1.plot(x, aug_low, "o-", color="#2f855a", linewidth=2, label="FNO Aug: test_low")
    ax1.plot(x, aug_mid, "s-", color="#c53030", linewidth=2, label="FNO Aug: test_mid")
    ax1.plot(x, aug_high, "^-", color="#2b6cb0", linewidth=2, label="FNO Aug: test_high")
    ax1.plot(x, low_mid, "s--", color="#ed8936", linewidth=1.5, alpha=0.85, label="FNO Low: test_mid")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in n_vals])
    ax1.set_xlabel("Training Dataset Size N (lcurve, 1 seed)")
    ax1.set_ylabel("Mean Relative L2 Error")
    ax1.set_title("A. More Data Sharply Helps In-Range Splits", pad=8)
    ax1.set_ylim(-0.04, 1.38)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    ax2.plot(x, aug_band_high, "o-", color="#c53030", linewidth=2, label="FNO Aug: band_high (32–48)")
    ax2.plot(x, low_band_high, "s--", color="#2b6cb0", linewidth=1.8, label="FNO Low: band_high (32–48)")
    ax2.axhline(1.0, color="#2d3748", linestyle="--", linewidth=1.2, label="Zero predictor (1.000)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in n_vals])
    ax2.set_xlabel("Training Dataset Size N (lcurve, 1 seed)")
    ax2.set_ylabel("Mean Relative L2 Error")
    ax2.set_title("B. Unseen Band High Remains Near/Above 1.0", pad=8)
    ax2.set_ylim(0.85, 1.28)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(pad=1.4)
    plt.savefig("poster_fig7_dataset_size.png", dpi=300)
    plt.close(fig)
    print("Saved poster_fig7_dataset_size.png")


def make_fig8():
    cutoffs = ["K=8\n(low)", "K=16\n(aug)", "K=24\n(aug)", "K=32\n(aug)"]
    x = np.arange(len(cutoffs))

    test_mid = np.array([1.005, 0.458, 0.393, 0.349])
    test_high = np.array([1.186, 0.911, 0.793, 0.732])
    band_ctrl = np.array([1.214, 1.146, 0.944, 0.701])
    band_gap = np.array([1.131, 1.079, 1.013, 0.969])

    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=300)

    ax.plot(x, test_mid, "o-", color="#2f855a", linewidth=2, label="test_mid (9–24)")
    ax.plot(x, band_ctrl, "s-", color="#2b6cb0", linewidth=2, label="band_ctrl (17–24 only)")
    ax.plot(x, test_high, "^-", color="#c53030", linewidth=2, label="test_high (32–48 incl. low)")
    ax.plot(x, band_gap, "d--", color="#805ad5", linewidth=1.8, label="band_gap (25–31 only)")
    ax.axhline(1.0, color="#2d3748", linestyle="--", linewidth=1.2, label="Zero predictor (1.000)")

    ax.set_xticks(x)
    ax.set_xticklabels(cutoffs)
    ax.set_xlabel("Training Frequency Cutoff (cutoff sweep)")
    ax.set_ylabel("Mean Relative L2 Error")
    ax.set_title("Higher Training Cutoffs Help Covered Splits, Not Unseen Bands")
    ax.set_ylim(0.2, 1.32)
    ax.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    plt.tight_layout()
    plt.savefig("poster_fig8_cutoff_sweep.png", dpi=300)
    plt.close(fig)
    print("Saved poster_fig8_cutoff_sweep.png")


def main():
    make_fig3()

    scat_path = Path("scattering_test.json")
    if scat_path.exists():
        scat_data = json.loads(scat_path.read_text())["results"]
        make_fig6(scat_data)
    else:
        print("Skipping Fig 6: scattering_test.json not found.")

    make_fig7()
    make_fig8()


if __name__ == "__main__":
    main()