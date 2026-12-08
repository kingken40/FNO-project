"""Validate the band-only test data made by fno_frequency_dataset_v5.py.

Shows the sine modes present in the first starting wave of a chosen band split, to
confirm it only contains its intended range (control 17-24, middle 25-31, high 32-48).
Original check by a teammate; made portable (dataset path and split are arguments).

  python code/tools/validate_band_only.py data/smoke/base/frequency_extension_dataset.npz --split high
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dataset", help="path to frequency_extension_dataset.npz")
ap.add_argument("--split", default="high", choices=["control", "middle", "high"])
ap.add_argument("--sample", type=int, default=0)
args = ap.parse_args()

data = np.load(args.dataset)
u0 = data[f"X_test_band_{args.split}"][args.sample, 0, :]
n = len(u0)
x = np.linspace(0, 1, n)

for k in range(1, 61):                       # measure modes 1 through 60
    coefficient = (2.0 / (n - 1)) * np.sum(u0 * np.sin(k * np.pi * x))
    if abs(coefficient) > 1e-4:              # show modes with a noticeable coefficient
        print(f"Mode {k}: {abs(coefficient):.6f}")
