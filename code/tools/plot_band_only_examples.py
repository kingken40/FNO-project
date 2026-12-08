"""Plot one example starting wave from each band-only test split.

Original plot by a teammate; made portable (dataset path and output file are arguments).

  python code/tools/plot_band_only_examples.py data/smoke/base/frequency_extension_dataset.npz
"""
import argparse
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument("dataset", help="path to frequency_extension_dataset.npz")
ap.add_argument("--out", default="band_only_examples.png")
ap.add_argument("--show", action="store_true", help="also open an interactive window")
args = ap.parse_args()
if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = np.load(args.dataset)
bands = [("control", "Control Band (Modes 17-24 Only)"),
         ("middle", "Middle Band (Modes 25-31 Only)"),
         ("high", "High-Frequency Band (Modes 32-48 Only)")]

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for ax, (name, title) in zip(axes, bands):
    u0 = data[f"X_test_band_{name}"][0, 0, :]
    ax.plot(np.linspace(0, 1, len(u0)), u0)
    ax.set_title(title)
    ax.set_ylabel("u0(x)")
axes[2].set_xlabel("x")
plt.tight_layout()
plt.savefig(args.out, dpi=200)
if args.show:
    plt.show()
print("saved", args.out)
