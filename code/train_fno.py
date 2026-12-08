#!/usr/bin/env python3
"""Train FNOs on the frequency-experiment datasets and evaluate on every test
split present (low / mid / high plus the v3 band-only splits).

Built on train_fno_frequency_neuralop16*.py. Additions for the Person-2 tasks:

  #5  learning curve      --train-subset N   (use the first N training samples)
  #7  cutoff sweep        --data <other dataset> --test-data <base dataset> --tags aug
  #8  n_modes sweep       --n-modes 16 | 30 | 100
  #9  fair comparison     --patience, --scheduler {none,plateau,cosine}, --lr-factor,
                          --lr-patience, --min-lr, --min-delta, --stop-at-min-lr
  #12 multiple seeds      --seeds 2026 2027 2028   (default)
  logs / checkpoints      per-epoch history -> training_history.json, per-seed
                          checkpoints, --reuse-checkpoints to resume a crashed run

Examples:
  python train_fno.py --data data/base/frequency_extension_dataset.npz
  python train_fno.py --scheduler plateau --patience 30 --out-dir results/x
  python train_fno.py --seeds 2026 --epochs 2 --train-subset 32   # smoke test

NOTE ON n_modes: in the neuraloperator package a 1-D FNO with n_modes=(M,) keeps
M//2 + 1 rFFT modes (frequencies 0..M//2). n_modes=16 keeps 0-8 cycles
(about sine k <= 16); n_modes=30 keeps 0-15 cycles (about k <= 30).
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

# The v3 generator names the band-only splits band_ctrl / band_gap / band_high;
# the teammate's v4 generator names them band_control / band_middle / band_high.
# Whichever are present in the dataset are evaluated.
ALL_TESTS = ["low", "mid", "high", "band_ctrl", "band_gap", "band_control", "band_middle", "band_high"]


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


def select_training_rows(data: dict, tag: str, n_subset: int):
    """Row indices of train_<tag> to use for --train-subset N (0 = everything).

    * Normal case: the first N rows.
    * Additive augmentation (v4 generator: train_aug = all of train_low followed
      by extra moderate-frequency samples): taking the first N rows would return
      ONLY low-frequency samples, silently turning the aug model into the low
      model. Instead keep the first N low rows plus the matching share of extras
      (same low:extra ratio as the full set), so the design is preserved.
    Returns (indices, mode_string).
    """
    n_avail = data[f"X_train_{tag}"].shape[0]
    if n_subset == 0:
        return np.arange(n_avail), "all"
    if tag == "aug" and "X_train_low" in data:
        n_low = data["X_train_low"].shape[0]
        if n_avail > n_low and np.array_equal(data["X_train_aug"][:n_low], data["X_train_low"]):
            if n_subset > n_low:
                raise ValueError(f"--train-subset {n_subset} exceeds the {n_low} low-frequency "
                                 f"samples that train_aug is built on.")
            n_extra = n_avail - n_low
            k_extra = int(round(n_subset * n_extra / n_low))
            idx = np.concatenate([np.arange(n_subset), np.arange(n_low, n_low + k_extra)])
            return idx, f"additive({n_subset} low + {k_extra} extra)"
    if n_subset > n_avail:
        raise ValueError(f"--train-subset {n_subset} exceeds the {n_avail} samples in train_{tag}.")
    return np.arange(n_subset), "prefix"


def check_xy(name: str, X: np.ndarray, Y: np.ndarray) -> None:
    if (X.ndim != 3 or X.shape[0] == 0 or X.shape[1] != 2
            or Y.shape != (X.shape[0], 1, X.shape[2])):
        raise ValueError(f"Invalid shapes for {name}: X={X.shape}, Y={Y.shape}")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError(f"{name} contains NaN or infinite values.")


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
    """Discrete sine coefficients e_k, k=1..N-2, of (B, N) fields on the node
    grid x_j = j/(N-1). Matches the sin(k*pi*x) basis used for u0."""
    n = err.shape[-1]
    x = np.linspace(0.0, 1.0, n)
    k = np.arange(1, n - 1)[:, None]
    basis = np.sin(k * np.pi * x[None, :])            # (N-2, N)
    return (2.0 / (n - 1)) * err @ basis.T            # (B, N-2)


def oracle_error(Y: np.ndarray, kmax: int) -> float:
    """Relative L2 error of the TRUE solution truncated to sine modes <= kmax.
    This is what a model scores if it predicts modes 1..kmax perfectly and
    nothing above them."""
    y = Y[:, 0].astype(np.float64)
    n = y.shape[-1]
    k = np.arange(1, n - 1)[:, None]
    basis = np.sin(k * np.pi * np.linspace(0.0, 1.0, n)[None, :])
    coeffs = (2.0 / (n - 1)) * y @ basis.T
    coeffs[:, kmax:] = 0.0
    rec = coeffs @ basis
    return float(np.mean(np.linalg.norm(rec - y, axis=1) / np.linalg.norm(y, axis=1)))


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


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def make_scheduler(opt, args):
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=args.lr_factor,
            patience=args.lr_patience, min_lr=args.min_lr)
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=args.min_lr)
    return None


def train_one(tag, seed, Xtr, Ytr, Xva, Yva, args, device):
    """Train one model; returns (model restored to best-val weights, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MaskedFNO(args.n_modes, args.hidden, args.layers, Xtr.shape[-1],
                      dirichlet=not args.no_dirichlet).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = make_scheduler(opt, args)

    hist = {"train_loss": [], "val_loss": [], "lr": [], "epoch_seconds": []}
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    ref_val = float("inf")   # last 'significant' best: patience counts epochs since it improved by > min_delta
    gen = torch.Generator().manual_seed(seed)
    t_start = time.perf_counter()
    epoch = 0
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
        if not np.isfinite(val):
            raise RuntimeError(f"Non-finite validation loss for {tag}, seed={seed}, epoch={epoch}.")
        epoch_s = time.perf_counter() - t_epoch

        lr_now = opt.param_groups[0]["lr"]
        hist["train_loss"].append(total / len(Xtr))
        hist["val_loss"].append(val)
        hist["lr"].append(lr_now)
        hist["epoch_seconds"].append(epoch_s)

        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
            # Newer torch versions leak a '_metadata' key into the deep copy,
            # which load_state_dict rejects.
            best_state.pop("_metadata", None)
        # Early-stopping patience only resets on an improvement larger than --min-delta
        # (with the default 0 this is identical to resetting on any improvement).
        if val < ref_val - args.min_delta:
            ref_val, bad = val, 0
        else:
            bad += 1

        if sched is not None:
            sched.step(val) if args.scheduler == "plateau" else sched.step()
            if (args.stop_at_min_lr and args.scheduler == "plateau" and args.min_lr > 0
                    and opt.param_groups[0]["lr"] <= args.min_lr * (1 + 1e-9)):
                print(f"    [{tag} seed={seed}] stopped at epoch {epoch}: learning rate reached "
                      f"--min-lr {args.min_lr:g} (best val {best_val:.4f} @ epoch {best_epoch})", flush=True)
                break

        if epoch == 1 or epoch % 10 == 0:
            print(f"    [{tag} seed={seed}] epoch {epoch:3d}  train {total/len(Xtr):.4f}  "
                  f"val {val:.4f}  lr {lr_now:.1e} ({epoch_s:.2f}s)", flush=True)
        if bad >= args.patience:
            print(f"    [{tag} seed={seed}] early stop at epoch {epoch} "
                  f"(best val {best_val:.4f} @ epoch {best_epoch})", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"No valid checkpoint was produced for {tag}, seed={seed}.")
    model.load_state_dict(best_state)
    hist.update(best_val=best_val, best_epoch=best_epoch, epochs_run=epoch,
                train_seconds=time.perf_counter() - t_start)
    return model, hist


def clean_state_dict(sd) -> dict:
    """Drop the stray '_metadata' entry that some torch versions put in state dicts."""
    return {k: v for k, v in sd.items() if k != "_metadata"}


def make_signature(args, tag, seed, n_train_used, n_points, subset_mode="all") -> dict:
    """Everything that determines a trained model; used to validate reuse."""
    sig = {
        "tag": tag, "seed": int(seed), "n_modes": args.n_modes, "hidden": args.hidden,
        "layers": args.layers, "lr": args.lr, "batch_size": args.batch_size,
        "epochs": args.epochs, "patience": args.patience, "scheduler": args.scheduler,
        "lr_factor": args.lr_factor, "lr_patience": args.lr_patience,
        "min_lr": args.min_lr, "dirichlet": not args.no_dirichlet,
        "train_subset": int(n_train_used), "subset_mode": subset_mode, "n_points": int(n_points),
        "train_data": str(args.data.resolve()),
    }
    # Only recorded when used, so checkpoints made before these options existed stay reusable.
    if args.min_delta:
        sig["min_delta"] = args.min_delta
    if args.stop_at_min_lr:
        sig["stop_at_min_lr"] = True
    return sig


def try_load_checkpoint(path: Path, signature: dict, device):
    if not path.exists():
        return None
    try:
        ck = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:  # corrupt / incompatible file
        print(f"    could not read {path.name} ({exc}); retraining")
        return None
    if ck.get("train_signature") != signature:
        print(f"    {path.name} was trained with different settings; retraining")
        return None
    cfg = ck["model_config"]
    model = MaskedFNO(cfg["n_modes"], cfg["hidden_channels"], cfg["n_layers"],
                      cfg["n_points"], cfg["dirichlet"]).to(device)
    model.load_state_dict(clean_state_dict(ck["model_state_dict"]))
    return model, ck.get("history", {})


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path,
                   default=Path("frequency_extension_data/frequency_extension_dataset.npz"),
                   help="Dataset providing the train/val splits.")
    p.add_argument("--test-data", type=Path, default=None,
                   help="Dataset providing the test splits (default: same as --data). "
                        "Use this so every cutoff-sweep model is scored on identical test sets.")
    p.add_argument("--out-dir", type=Path, default=Path("fno_results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    p.add_argument("--tags", nargs="+", choices=["low", "aug"], default=["low", "aug"],
                   help="Which training sets to train on.")
    p.add_argument("--tests", nargs="+", choices=ALL_TESTS, default=None,
                   help="Test splits to evaluate (default: every one present).")
    p.add_argument("--train-subset", type=int, default=0,
                   help="Use only the first N training samples (0 = all). Validation set is unchanged.")
    p.add_argument("--n-modes", type=int, default=16,
                   help="neuralop n_modes; a 1-D FNO keeps n_modes//2+1 rFFT modes.")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10, help="Early-stopping patience (epochs).")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="Smallest validation improvement that counts for early stopping (default 0 = any "
                        "improvement). Try 0.001 so tiny ticks at a ~1e-6 learning rate stop resetting patience.")
    p.add_argument("--stop-at-min-lr", action="store_true",
                   help="plateau scheduler: stop once the learning rate has decayed to --min-lr.")
    p.add_argument("--scheduler", choices=["none", "plateau", "cosine"], default="none")
    p.add_argument("--lr-factor", type=float, default=0.5, help="plateau: LR multiplier on decay.")
    p.add_argument("--lr-patience", type=int, default=5, help="plateau: epochs without improvement before decay.")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--no-dirichlet", action="store_true")
    p.add_argument("--reuse-checkpoints", action="store_true",
                   help="If a checkpoint with identical settings exists, load it instead of retraining.")
    p.add_argument("--oracle-k", type=int, nargs="*", default=[8, 24],
                   help="Report 'true solution truncated to modes <= K' reference errors.")
    args = p.parse_args()

    if args.min_delta < 0:
        p.error("--min-delta must be >= 0.")
    if args.epochs < 1 or args.patience < 1:
        p.error("--epochs and --patience must both be positive.")
    if args.batch_size < 1 or args.hidden < 1 or args.layers < 1:
        p.error("--batch-size, --hidden, and --layers must all be positive.")
    if args.n_modes < 2 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("--n-modes must be >= 2 and --lr must be finite and positive.")
    if not args.seeds:
        p.error("At least one seed is required.")
    if args.train_subset < 0:
        p.error("--train-subset must be >= 0.")
    if not (0.0 < args.lr_factor < 1.0) or args.lr_patience < 1 or args.min_lr < 0:
        p.error("--lr-factor must be in (0,1), --lr-patience >= 1, --min-lr >= 0.")
    if args.scheduler == "plateau" and args.lr_patience >= args.patience:
        print("WARNING: --lr-patience >= --patience; early stopping will trigger before the LR ever decays.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data = load_data(args.data)
    test_data = data if args.test_data is None else load_data(args.test_data)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Validate what we need ----
    tags = list(args.tags)
    needed = [f"{pre}_{kind}_{tag}" for tag in tags for kind in ("train", "val") for pre in ("X", "Y")]
    missing = [k for k in needed if k not in data]
    if missing:
        raise KeyError(f"{args.data} is missing required arrays: {', '.join(missing)}")

    available = [t for t in ALL_TESTS if f"X_test_{t}" in test_data and f"Y_test_{t}" in test_data]
    tests = list(args.tests) if args.tests else available
    absent = [t for t in tests if t not in available]
    if absent:
        raise KeyError(f"Requested test splits not present: {absent} (available: {available})")
    if not tests:
        raise KeyError("No test splits found in the test dataset.")

    point_counts = set()
    for tag in tags:
        for kind in ("train", "val"):
            check_xy(f"{kind}_{tag}", data[f"X_{kind}_{tag}"], data[f"Y_{kind}_{tag}"])
            point_counts.add(data[f"X_{kind}_{tag}"].shape[-1])
    for t in tests:
        check_xy(f"test_{t}", test_data[f"X_test_{t}"], test_data[f"Y_test_{t}"])
        point_counts.add(test_data[f"X_test_{t}"].shape[-1])
    if len(point_counts) != 1:
        raise ValueError(f"All splits must use the same spatial grid; found {sorted(point_counts)}")
    n_points = point_counts.pop()
    if args.n_modes > n_points:
        raise ValueError(f"--n-modes ({args.n_modes}) cannot exceed the grid size ({n_points}).")

    rows, subset_mode, n_used = {}, {}, {}
    for tag in tags:
        rows[tag], subset_mode[tag] = select_training_rows(data, tag, args.train_subset)
        n_used[tag] = len(rows[tag])
    print(f"Grid points: {n_points} | tags: {tags} | tests: {tests}")
    print(f"Training samples used: {n_used} (subset mode: {subset_mode}) | n_modes={args.n_modes} | lr={args.lr} | "
          f"patience={args.patience} | scheduler={args.scheduler}")

    Xte = {t: to_tensor(test_data[f"X_test_{t}"], device) for t in tests}
    Yte = {t: to_tensor(test_data[f"Y_test_{t}"], device) for t in tests}

    per_sample = {g: {t: [] for t in tests} for g in tags}
    spectra = {g: {t: [] for t in tests} for g in tags}
    histories, train_info = {}, {g: [] for g in tags}

    for tag in tags:
        n = n_used[tag]
        Xtr = to_tensor(data[f"X_train_{tag}"][rows[tag]], device)
        Ytr = to_tensor(data[f"Y_train_{tag}"][rows[tag]], device)
        Xva = to_tensor(data[f"X_val_{tag}"], device)
        Yva = to_tensor(data[f"Y_val_{tag}"], device)

        for seed in args.seeds:
            t0 = time.time()
            print(f"\n=== Training FNO on train_{tag} (seed {seed}, n_train={n}) ===", flush=True)
            checkpoint_path = args.out_dir / f"fno_{tag}_seed{seed}.pt"
            signature = make_signature(args, tag, seed, n, n_points, subset_mode[tag])

            loaded = try_load_checkpoint(checkpoint_path, signature, device) if args.reuse_checkpoints else None
            if loaded is not None:
                model, hist = loaded
                print(f"    reused checkpoint: {checkpoint_path}")
            else:
                model, hist = train_one(tag, seed, Xtr, Ytr, Xva, Yva, args, device)
                torch.save(
                    {
                        "model_state_dict": clean_state_dict(model.state_dict()),
                        "model_config": {
                            "n_modes": args.n_modes, "hidden_channels": args.hidden,
                            "n_layers": args.layers, "n_points": int(n_points),
                            "dirichlet": not args.no_dirichlet,
                        },
                        "train_signature": signature,
                        "history": hist,
                        "seed": seed,
                        "dataset_metadata": data.get("_metadata"),
                    },
                    checkpoint_path,
                )
                print(f"    saved checkpoint: {checkpoint_path}")

            histories[f"{tag}_seed{seed}"] = hist
            train_info[tag].append({k: hist.get(k) for k in
                                    ("best_val", "best_epoch", "epochs_run", "train_seconds")} | {"seed": seed})

            for t in tests:
                pred = predict(model, Xte[t])
                per_sample[tag][t].append(rel_l2_per_sample(pred, Yte[t]).cpu().numpy())
                err = (pred - Yte[t]).squeeze(1).cpu().numpy()
                spectra[tag][t].append((sine_coeffs(err) ** 2).mean(axis=0))
            print(f"    done in {time.time()-t0:.0f}s", flush=True)

    # ---- Reference baselines (no training) ----
    cfg_meta = (test_data.get("_metadata") or {}).get("config", {})
    final_time = cfg_meta.get("final_time")
    ref_fns = {"zero": lambda X, Y: np.zeros_like(Y)}
    if final_time is not None and abs(float(final_time) - 1.0) < 1e-9:
        # Exact for constant c with T=1 (d'Alembert reflection); only meaningful then.
        ref_fns["reflect_-u0(1-x)"] = lambda X, Y: -X[:, :1, ::-1]
    baselines = {}
    for name, fn in ref_fns.items():
        baselines[name] = {}
        for t in tests:
            X, Y = test_data[f"X_test_{t}"], test_data[f"Y_test_{t}"]
            tn = np.linalg.norm(Y.reshape(len(Y), -1), axis=1)
            en = np.linalg.norm((fn(X, Y) - Y).reshape(len(Y), -1), axis=1)
            baselines[name][t] = float(np.mean(en / np.maximum(tn, np.finfo(np.float32).eps)))
    for k in args.oracle_k:
        baselines[f"oracle_modes<={k}"] = {
            t: oracle_error(test_data[f"Y_test_{t}"], k) for t in tests}

    # ---- Summaries ----
    summary = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "tags": tags, "tests": tests, "n_points": n_points,
        "n_train_used": n_used, "subset_mode": subset_mode, "dataset_metadata": data.get("_metadata"),
        "fno": {}, "baselines": baselines, "training": train_info,
    }
    width = 15
    print("\n" + "=" * (20 + width * len(tests)))
    print(f"Mean relative L2 error (mean ± std over {len(args.seeds)} seeds of the test-set mean)")
    print(f"{'train set':<20}" + "".join(f"{'test_'+t:>{width}}" for t in tests))
    for tag in tags:
        row, summary["fno"][tag] = f"{'train_'+tag:<20}", {}
        for t in tests:
            seed_means = np.array([e.mean() for e in per_sample[tag][t]])
            summary["fno"][tag][t] = {"mean": float(seed_means.mean()),
                                      "std": float(seed_means.std(ddof=0)),
                                      "per_seed": seed_means.tolist()}
            row += f"{seed_means.mean():>{width - 6}.4f}±{seed_means.std():.3f}"
        print(row)
    for name, vals in baselines.items():
        print(f"{name:<20}" + "".join(f"{vals[t]:>{width}.4f}" for t in tests))
    print("=" * (20 + width * len(tests)))

    # ---- Save everything ----
    truth_spec = {t: (sine_coeffs(test_data[f"Y_test_{t}"][:, 0].astype(np.float64)) ** 2).mean(axis=0)
                  for t in tests}
    np.savez_compressed(
        args.out_dir / "fno_results.npz",
        **{f"err_{g}_{t}": np.stack(per_sample[g][t]) for g in tags for t in tests},
        **{f"spec_{g}_{t}": np.stack(spectra[g][t]) for g in tags for t in tests},
        **{f"truth_spec_{t}": truth_spec[t] for t in tests},
        **{f"Ku_test_{t}": test_data[f"Ku_test_{t}"] for t in tests if f"Ku_test_{t}" in test_data},
        **{f"Kmin_test_{t}": test_data[f"Kmin_test_{t}"] for t in tests if f"Kmin_test_{t}" in test_data},
        seeds=np.asarray(args.seeds, dtype=np.int64),
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "training_history.json").write_text(json.dumps(histories))
    print(f"Saved results to {args.out_dir}/")

    # ---- Optional plot: mean squared error per sine mode, one panel per test ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ncols = min(3, len(tests))
        nrows = (len(tests) + ncols - 1) // ncols
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows),
                                sharey=True, squeeze=False)
        for ax in axs.flat[len(tests):]:
            ax.axis("off")
        for ax, t in zip(axs.flat, tests):
            for g, col in zip(("low", "aug"), ("tab:blue", "tab:red")):
                if g in tags:
                    s = np.stack(spectra[g][t]).mean(axis=0)
                    ax.loglog(np.arange(1, len(s) + 1), s, color=col, label=f"train_{g}")
            ax.set_title(f"test_{t}")
            ax.set_xlabel("sine mode k")
            ax.grid(alpha=0.3)
        for row_axes in axs:
            row_axes[0].set_ylabel("mean squared error coeff.")
        axs[0][0].legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "spectral_error.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
