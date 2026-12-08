#!/usr/bin/env python3
"""Measure target accuracy of the wave solver vs. a much finer reference.

For each (Ku, refine, cfl) it draws random samples on the finest grid, solves
at the candidate resolution and at the reference resolution, subsamples both
to the stored n_points grid, and reports mean relative L2 error.

Usage: python code/check_solver_accuracy.py --ku 8 24 48 --refine 4 8 16 --cfl 0.8
"""
import argparse, importlib.util, itertools
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--module", default=str(Path(__file__).resolve().parent / "fno_frequency_dataset_v5.py"))
p.add_argument("--n-points", type=int, default=128)
p.add_argument("--ku", type=int, nargs="+", default=[8, 24, 48])
p.add_argument("--refine", type=int, nargs="+", default=[1, 4, 8, 16])
p.add_argument("--cfl", type=float, nargs="+", default=[0.4, 0.9])
p.add_argument("--ref-refine", type=int, default=32, help="reference refinement (must be a multiple of every --refine)")
p.add_argument("--n-samples", type=int, default=5)
p.add_argument("--final-time", type=float, default=1.0)
p.add_argument("--kc", type=int, default=2)
p.add_argument("--amp", type=float, default=0.15)
a = p.parse_args()

spec = importlib.util.spec_from_file_location("g", a.module)
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

nf = (a.n_points - 1) * a.ref_refine + 1
print(f"Reference: {a.ref_refine}x refinement ({nf} points), T={a.final_time}")
print(f"{'Ku':>4} {'refine':>7} {'cfl':>5} {'rel L2 err':>11}")

for ku in a.ku:
    # Same random samples reused for every setting, drawn on the finest grid.
    rng = np.random.default_rng(12345 + ku)
    samples = [g.generate_one_input(rng=rng, n_points=nf, ku=ku, kc=a.kc,
                                    wave_speed_amplitude=a.amp)[1:] for _ in range(a.n_samples)]
    for cfl in a.cfl:
        refs = [g.solve_wave(u0, c, a.final_time, cfl)[::a.ref_refine] for u0, c in samples]
        for r in a.refine:
            step = a.ref_refine // r
            errs = []
            for (u0, c), ref in zip(samples, refs):
                u = g.solve_wave(u0[::step], c[::step], a.final_time, cfl)[::r]
                errs.append(np.linalg.norm(u - ref) / np.linalg.norm(ref))
            print(f"{ku:>4} {r:>7} {cfl:>5} {np.mean(errs):>11.4f}")
