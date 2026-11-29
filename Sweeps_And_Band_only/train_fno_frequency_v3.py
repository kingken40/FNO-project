#!/usr/bin/env python3
"""Train FNOs on the low-frequency and frequency-augmented datasets and
evaluate both on the shared test splits.

Test splits evaluated:
  test_low, test_mid, test_high        (cutoff-style: modes 1..Ku)
  test_band_ctrl/gap/high              (band-only: modes k_lo..k_hi), if present
                                       in the archive (made by
                                       fno_frequency_dataset_v3.py)

Usage:
  python train_fno_frequency_v3.py                       # 3 seeds, both models
  python train_fno_frequency_v3.py --seeds 2026 --epochs 5   # quick smoke test
  python train_fno_frequency_v3.py --n-modes 16               # sweep truncation

Requires: torch, neuraloperator (pip install torch neuraloperator), numpy.
Optional: matplotlib (for the spectral-error plot).

NOTE ON n_modes: NeuralOperator's FNO `n_modes=(16,)` requests 16 retained
spectral modes in 1-D. This script defaults to 16 to match the paper's
reported 16 retained modes. Do not double this value based on the rFFT's
one-sided representation; the library parameter is already the requested
number of retained modes.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from neuralop.models import FNO


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files if k != "metadata_json"}
        metadata = None
        if "metadata_json" in d.files:
            metadata = json.loads(str(d["metadata_json"].item()))
    arrays["_metadata"] = metadata
    return arrays


def to_tensor(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).float().to(device)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def rel_l2_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample relative L2 error, shape (B,). Inputs: (B, 1, N)."""
    num = torch.linalg.vector_norm((pred - target).flatten(1), dim=1)
    den = torch.linalg.vector_norm(target.flatten(1), dim=1).clamp_min(
        torch.finfo(target.dtype).eps
    )
    return num / den


def sine_coeffs(err: np.ndarray) -> np.ndarray:
    """Discrete sine coefficients e_k, k=1..N-2, of (B, N) error fields on the
    node grid x_j = j/(N-1). Matches the sin(k*pi*x) basis used for u0."""
    n = err.shape[-1]
    x = np.linspace(0.0, 1.0, n)
    k = np.arange(1, n - 1)[:, None]
    basis = np.sin(k * np.pi * x[None, :])            # (N-2, N)
    return (2.0 / (n - 1)) * err @ basis.T            # (B, N-2)


CORE_TESTS = ["low", "mid", "high"]
BAND_TESTS = ["band_ctrl", "band_gap", "band_high"]
TRAIN_SPLITS = ("train_low", "train_aug", "val_low", "val_aug")


def check_dataset(data: dict) -> list:
    """Validate the archive and return the list of test-split names to use
    (core tests plus whichever band-only tests are present)."""
    band_present = [t for t in BAND_TESTS
                    if f"X_test_{t}" in data or f"Y_test_{t}" in data]
    if not band_present:
        print("NOTE: no band-only test splits found in the archive; evaluating the "
              "core tests only. Regenerate with fno_frequency_dataset_v3.py to add them.")
    tests = CORE_TESTS + band_present

    required = [f"{p}_{s}" for s in TRAIN_SPLITS for p in ("X", "Y")]
    required += [f"{p}_test_{t}" for t in tests for p in ("X", "Y")]
    required += [f"Ku_test_{t}" for t in tests]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError("Dataset archive is missing required arrays: " + ", ".join(missing))

    pairs = [(s, f"X_{s}", f"Y_{s}") for s in TRAIN_SPLITS]
    pairs += [(f"test_{t}", f"X_test_{t}", f"Y_test_{t}") for t in tests]
    for label, xk, yk in pairs:
        X, Y = data[xk], data[yk]
        if (X.ndim != 3 or X.shape[0] == 0 or X.shape[1] != 2
                or Y.shape != (X.shape[0], 1, X.shape[2])):
            raise ValueError(f"Invalid shapes for {label}: X={X.shape}, Y={Y.shape}")
    point_counts = {data[xk].shape[-1] for _, xk, _ in pairs}
    if len(point_counts) != 1:
        raise ValueError(f"All splits must use the same spatial grid; found {sorted(point_counts)}")
    if not all(np.all(np.isfinite(data[key])) for key in required):
        raise ValueError("Dataset contains NaN or infinite values.")
    return tests


def sine_basis(n: int) -> np.ndarray:
    """(n-2, n) matrix whose rows are sin(k*pi*x_j), k=1..n-2."""
    x = np.linspace(0.0, 1.0, n)
    k = np.arange(1, n - 1)[:, None]
    return np.sin(k * np.pi * x[None, :])


def rel_l2_np(pred: np.ndarray, Y: np.ndarray) -> float:
    """Mean per-sample relative L2 error (numpy), inputs (N, 1, n)."""
    num = np.linalg.norm((pred - Y).reshape(len(Y), -1), axis=1)
    den = np.maximum(np.linalg.norm(Y.reshape(len(Y), -1), axis=1),
                     np.finfo(np.float32).eps)
    return float(np.mean(num / den))


def support_cutoffs(data: dict) -> tuple:
    """(low_max, aug_max, final_time) from dataset metadata, with fallbacks."""
    cfg = (data.get("_metadata") or {}).get("config", {})
    low_max = int(cfg.get("low_ku_range", [1, 8])[1])
    aug_max = int(cfg.get("augmented_ku_range", [1, 24])[1])
    return low_max, aug_max, cfg.get("final_time")


def compute_baselines(data: dict, tests: list) -> dict:
    """Reference scores that need no training.

    zero            : predict 0 (relative error 1.0 by definition)
    reflect_-u0(1-x): exact for constant c=1 at T=1; only included if T == 1
    oracle_k<=K     : the TRUE solution truncated to sine modes 1..K. This is
                      what a model would score if it predicted every mode up to
                      K perfectly and nothing above. Use K = low_max and
                      K = aug_max (the edges of the two training supports).
    """
    low_max, aug_max, final_time = support_cutoffs(data)
    n = data[f"X_test_{tests[0]}"].shape[-1]
    B = sine_basis(n)
    out = {"zero": {}}
    use_reflect = final_time is not None and abs(float(final_time) - 1.0) < 1e-12
    if use_reflect:
        out["reflect_-u0(1-x)"] = {}
    for K in (low_max, aug_max):
        out[f"oracle_k<={K}"] = {}
    for t in tests:
        X, Y = data[f"X_test_{t}"], data[f"Y_test_{t}"]
        out["zero"][t] = rel_l2_np(np.zeros_like(Y), Y)
        if use_reflect:
            out["reflect_-u0(1-x)"][t] = rel_l2_np(-X[:, :1, ::-1], Y)
        coeffs = (2.0 / (n - 1)) * Y[:, 0] @ B.T
        for K in (low_max, aug_max):
            c = coeffs.copy()
            c[:, K:] = 0.0
            out[f"oracle_k<={K}"][t] = rel_l2_np((c @ B)[:, None, :], Y)
    return out


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class MaskedFNO(torch.nn.Module):
    """FNO + hard Dirichlet mask (zero at both ends), as in the paper's
    'Dirichlet output envelope'."""

    def __init__(self, n_modes: int, hidden: int, layers: int, n_points: int,
                 dirichlet: bool = True):
        super().__init__()
        self.net = FNO(
            n_modes=(n_modes,),
            in_channels=2,            # (u0, c); the grid channel is added internally
            out_channels=1,
            hidden_channels=hidden,
            n_layers=layers,
        )
        mask = torch.ones(1, 1, n_points)
        if dirichlet:
            mask[..., 0] = 0.0
            mask[..., -1] = 0.0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return self.net(x) * self.mask


@torch.no_grad()
def predict(model, X: torch.Tensor, bs: int = 256) -> torch.Tensor:
    model.eval()
    if len(X) == 0:
        raise ValueError("Cannot predict an empty dataset.")
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def train_one(tag: str, seed: int, data: dict, args, device) -> torch.nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, Ytr = to_tensor(data[f"X_train_{tag}"], device), to_tensor(data[f"Y_train_{tag}"], device)
    Xva, Yva = to_tensor(data[f"X_val_{tag}"], device), to_tensor(data[f"Y_val_{tag}"], device)

    model = MaskedFNO(args.n_modes, args.hidden, args.layers, Xtr.shape[-1],
                      dirichlet=not args.no_dirichlet).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val, best_state, bad = float("inf"), None, 0
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(Xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = rel_l2_per_sample(model(Xtr[idx]), Ytr[idx]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss for {tag}, seed={seed}, epoch={epoch}.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = rel_l2_per_sample(predict(model, Xva), Yva).mean().item()
        epoch_s =  time.perf_counter() - t_epoch
        if not np.isfinite(val):
            raise RuntimeError(f"Non-finite validation loss for {tag}, seed={seed}, epoch={epoch}.")
        if val < best_val:
            state = copy.deepcopy(model.state_dict())
            state.pop("_metadata", None)
            best_val, best_state, bad = val, state, 0
        else:
            bad += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"    [{tag} seed={seed}] epoch {epoch:3d}  train {total/len(Xtr):.4f}  val {val:.4f} ({epoch_s:.2f}s)")
        if bad >= args.patience:
            print(f"    [{tag} seed={seed}] early stop at epoch {epoch} (best val {best_val:.4f})")
            break

    if best_state is None:
        raise RuntimeError(f"No valid checkpoint was produced for {tag}, seed={seed}.")
    model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path,
                   default=Path("frequency_extension_data/frequency_extension_dataset.npz"))
    p.add_argument("--out-dir", type=Path, default=Path("fno_results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    p.add_argument("--n-modes", type=int, default=16,
                   help="Number of 1-D spectral modes retained by NeuralOperator (default: 16).")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--no-dirichlet", action="store_true")
    args = p.parse_args()

    if args.epochs < 1 or args.patience < 1:
        p.error("--epochs and --patience must both be positive.")
    if args.batch_size < 1 or args.hidden < 1 or args.layers < 1:
        p.error("--batch-size, --hidden, and --layers must all be positive.")
    if args.n_modes < 2 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("--n-modes must be >= 2 and --lr must be finite and positive.")
    if not args.seeds:
        p.error("At least one seed is required.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data = load_data(args.data)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tests = check_dataset(data)

    tags = ["low", "aug"]
    Xte = {t: to_tensor(data[f"X_test_{t}"], device) for t in tests}
    Yte = {t: to_tensor(data[f"Y_test_{t}"], device) for t in tests}

    # per_sample[tag][test] -> list over seeds of (n_test,) arrays
    per_sample = {g: {t: [] for t in tests} for g in tags}
    spectra = {g: {t: [] for t in tests} for g in tags}

    for tag in tags:
        for seed in args.seeds:
            t0 = time.time()
            print(f"\n=== Training FNO on train_{tag} (seed {seed}) ===")
            model = train_one(tag, seed, data, args, device)
            checkpoint_path = args.out_dir / f"fno_{tag}_seed{seed}.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "n_modes": args.n_modes,
                        "hidden_channels": args.hidden,
                        "n_layers": args.layers,
                        "n_points": int(data[f"X_train_{tag}"].shape[-1]),
                        "dirichlet": not args.no_dirichlet,
                    },
                    "seed": seed,
                    "dataset_metadata": data.get("_metadata"),
                },
                checkpoint_path,
            )
            print(f"    saved checkpoint: {checkpoint_path}")
            for t in tests:
                pred = predict(model, Xte[t])
                per_sample[tag][t].append(rel_l2_per_sample(pred, Yte[t]).cpu().numpy())
                err = (pred - Yte[t]).squeeze(1).cpu().numpy()
                spectra[tag][t].append((sine_coeffs(err) ** 2).mean(axis=0))
            print(f"    done in {time.time()-t0:.0f}s")

    baselines = compute_baselines(data, tests)

    # ---- Summaries ----
    summary = {"args": {k: str(v) for k, v in vars(args).items()},
               "dataset_metadata": data.get("_metadata"),
               "tests": tests, "fno": {}, "baselines": baselines}
    LW = 18
    rule = "=" * (LW + 16 * len(tests))
    print("\n" + rule)
    print(f"Mean relative L2 error (mean ± std over {len(args.seeds)} seeds of the test-set mean)")
    print(f"{'train set':<{LW}}" + "".join(f"{'test_'+t:>16}" for t in tests))
    for tag in tags:
        row, summary["fno"][tag] = f"{'train_'+tag:<{LW}}", {}
        for t in tests:
            seed_means = np.array([e.mean() for e in per_sample[tag][t]])
            summary["fno"][tag][t] = {"mean": float(seed_means.mean()), "std": float(seed_means.std(ddof=0)),
                                      "per_seed": seed_means.tolist()}
            row += f"{seed_means.mean():>10.4f}±{seed_means.std():.3f}"
        print(row)
    print("-" * len(rule))
    for name, vals in baselines.items():
        print(f"{name:<{LW}}" + "".join(f"{vals[t]:>16.4f}" for t in tests))
    print(rule)

    # Per-sample errors (all seeds) + spectra + Ku for later analysis / bootstrap CIs.
    np.savez_compressed(
        args.out_dir / "fno_results.npz",
        **{f"err_{g}_{t}": np.stack(per_sample[g][t]) for g in tags for t in tests},
        **{f"spec_{g}_{t}": np.stack(spectra[g][t]) for g in tags for t in tests},
        **{f"Ku_test_{t}": data[f"Ku_test_{t}"] for t in tests},
        **{f"Kmin_test_{t}": data[f"Kmin_test_{t}"] for t in tests if f"Kmin_test_{t}" in data},
        seeds=np.asarray(args.seeds, dtype=np.int64),
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results to {args.out_dir}/")

    # Optional plot: mean squared sine-mode error for every test split.
    # Dashed lines mark the top mode of the low-only and augmented training supports.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        low_max, aug_max, _ = support_cutoffs(data)
        ncols = min(3, len(tests))
        nrows = -(-len(tests) // ncols)
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                                sharey=True, squeeze=False)
        flat = axs.ravel()
        for ax, t in zip(flat, tests):
            for g, col in zip(tags, ["tab:blue", "tab:red"]):
                sp = np.stack(spectra[g][t]).mean(axis=0)
                ax.loglog(np.arange(1, len(sp) + 1), sp, color=col, label=f"train_{g}")
            ax.axvline(low_max, color="tab:blue", ls=":", lw=1)
            ax.axvline(aug_max, color="tab:red", ls=":", lw=1)
            ax.set_title(f"test_{t}")
            ax.set_xlabel("sine mode k")
            ax.grid(alpha=0.3)
        for ax in flat[len(tests):]:
            ax.axis("off")
        for r in range(nrows):
            axs[r, 0].set_ylabel("mean squared error coefficient")
        flat[0].legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "spectral_error.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
