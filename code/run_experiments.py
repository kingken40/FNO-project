#!/usr/bin/env python3
"""Cross-platform experiment runner (replaces the PowerShell scripts).

  python code/run_experiments.py generate --profile smoke     # make the datasets
  python code/run_experiments.py train    --profile smoke     # run the experiments + summary
  python code/run_experiments.py all      --profile smoke     # generate (if missing), train, summarize
  python code/run_experiments.py all                          # full "standard" profile

Useful flags:
  --profile {smoke,standard}   smoke = tiny pipeline check (minutes); standard = the real runs
  --only fairness,augdesign    run only some experiments (fairness, augdesign, nmodes, cutoff,
                               lcurve; capacity is optional and only runs when named)
  --force-data                 regenerate datasets that already exist
  --rerun                      delete the selected runs and retrain them from scratch
  --epochs N --label NAME      longer training in a separate results folder, e.g.
                               --epochs 400 --label long400  (data is shared, results are not)
  --dry-run                    print every command without running anything

It is resumable: finished runs (those with a summary.json) are skipped, and an interrupted
run resumes from its saved checkpoints. Output goes to <root>/data/<profile>,
<root>/results/<label> and <root>/logs/<label> (label defaults to the profile); tables and figures land in
results/<profile>/_summary/. Only the Python standard library is needed to run this file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = CODE_DIR.parent

GENERATOR = "fno_frequency_dataset_v5.py"
TRAINER = "train_fno.py"
SUMMARIZER = "summarize_results.py"

# ---- Dataset settings: change these together, for every experiment ----
DATASET = dict(n_points=256, solver_refine=4, cfl=0.8, final_time=1.0, kc=2,
               wave_speed_amplitude=0.15, seed=2026)
BASE_AUG_DESIGN = "mixed"      # design of train_aug in 'base' and the cutoff-sweep datasets (the reported results used "mixed")

# ---- Sizes / lengths per profile ----
PROFILES = {
    "smoke": dict(pool=48, main=32, n_val=16, n_test=16, epochs=2,
                  seeds_main=[2026], seeds_sweep=[2026], seeds_lcurve=[2026],
                  lcurve_sizes=[8, 16, 32, 48]),
    "standard": dict(pool=4000, main=1000, n_val=300, n_test=500, epochs=100,
                     seeds_main=[2026, 2027, 2028], seeds_sweep=[2026, 2027], seeds_lcurve=[2026],
                     lcurve_sizes=[500, 1000, 2000, 4000]),
}

# ---- Experiment definitions ----
N_MODES_DEFAULT = 16                    # neuraloperator keeps n_modes // 2 + 1 rFFT modes in 1-D
N_MODES_SWEEP = [16, 30, 100]
CUTOFF_VALUES = [8, 16, 24, 32]         # 8 = low-only model, 24 = base augmented set
CAPACITY_CONFIGS = [(64, 4), (128, 4), (128, 6), (256, 4)]   # (hidden width, layers); optional

RECIPE_PAPER = ["--patience", "10"]
RECIPE_LONG_PATIENCE = ["--patience", "30"]
RECIPE_LR_DECAY = ["--scheduler", "plateau", "--lr-factor", "0.5", "--lr-patience", "5", "--patience", "30"]
SWEEP_RECIPE = RECIPE_LR_DECAY          # recipe used by every experiment except 'fairness'

DEFAULT_EXPERIMENTS = ["fairness", "augdesign", "nmodes", "cutoff", "lcurve"]
OPTIONAL_EXPERIMENTS = ["capacity"]


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
def dataset_specs(p: dict) -> dict:
    """name -> extra generator arguments. Each dataset gets its own folder."""
    main = p["main"]
    mixed_size = int(round(main * 1.5))
    specs = {"base": ["--aug-design", BASE_AUG_DESIGN, "--n-train", p["pool"], "--n-test", p["n_test"]]}
    for k in CUTOFF_VALUES:
        if k in (8, 24):               # served by the base dataset
            continue
        specs[f"K{k}"] = ["--aug-design", BASE_AUG_DESIGN, "--n-train", main, "--n-test", 1,
                          "--moderate-ku-max", k, "--high-ku-min", max(32, k + 1)]
    specs["aug_mixed"] = ["--aug-design", "mixed", "--n-train", mixed_size, "--n-test", 1]
    specs["aug_additive"] = ["--aug-design", "additive", "--n-train", main, "--n-test", 1]
    return specs


def common_generator_args(p: dict) -> list:
    d = DATASET
    return ["--n-points", d["n_points"], "--solver-refine", d["solver_refine"], "--cfl", d["cfl"],
            "--final-time", d["final_time"], "--kc", d["kc"],
            "--wave-speed-amplitude", d["wave_speed_amplitude"], "--seed", d["seed"],
            "--n-validation", p["n_val"]]


def planned_runs(p: dict, wanted: list) -> list:
    """List of dicts: experiment, run, data (dataset name), seeds, extra args."""
    main, mixed = p["main"], int(round(p["main"] * 1.5))
    size_args = ["--train-subset", main, "--n-modes", N_MODES_DEFAULT]
    runs = []

    def add(exp, run, data, seeds, extra):
        runs.append(dict(experiment=exp, run=run, data=data, seeds=seeds, extra=[str(x) for x in extra]))

    if "fairness" in wanted:
        add("fairness", "paper", "base", p["seeds_main"], size_args + RECIPE_PAPER)
        add("fairness", "long_patience", "base", p["seeds_main"], size_args + RECIPE_LONG_PATIENCE)
        add("fairness", "lr_decay", "base", p["seeds_main"], size_args + RECIPE_LR_DECAY)
    if "augdesign" in wanted:
        da = ["--n-modes", N_MODES_DEFAULT] + SWEEP_RECIPE
        add("augdesign", "low_N", "base", p["seeds_sweep"], da + ["--tags", "low", "--train-subset", main])
        add("augdesign", "low_1p5N", "base", p["seeds_sweep"], da + ["--tags", "low", "--train-subset", mixed])
        add("augdesign", "aug_mixed", "aug_mixed", p["seeds_sweep"], da + ["--tags", "aug", "--train-subset", mixed])
        add("augdesign", "aug_additive", "aug_additive", p["seeds_sweep"], da + ["--tags", "aug", "--train-subset", main])
    if "nmodes" in wanted:
        for m in N_MODES_SWEEP:
            add("nmodes", f"m{m}", "base", p["seeds_sweep"],
                ["--train-subset", main, "--n-modes", m] + SWEEP_RECIPE)
    if "capacity" in wanted:
        for hidden, layers in CAPACITY_CONFIGS:
            add("capacity", f"h{hidden}_L{layers}", "base", p["seeds_sweep"],
                ["--train-subset", main, "--n-modes", N_MODES_DEFAULT, "--hidden", hidden,
                 "--layers", layers] + SWEEP_RECIPE)
    if "cutoff" in wanted:
        for k in CUTOFF_VALUES:
            data, tag = ("base", "low") if k == 8 else ("base", "aug") if k == 24 else (f"K{k}", "aug")
            add("cutoff", f"K{k:02d}", data, p["seeds_sweep"], size_args + ["--tags", tag] + SWEEP_RECIPE)
    if "lcurve" in wanted:
        for n in p["lcurve_sizes"]:
            add("lcurve", f"N{n:04d}", "base", p["seeds_lcurve"],
                ["--train-subset", n, "--n-modes", N_MODES_DEFAULT] + SWEEP_RECIPE)
    return runs


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
class Runner:
    def __init__(self, root: Path, profile: str, dry_run: bool, python: str,
                 label: str | None = None, epochs: int | None = None):
        self.root = root.resolve()
        self.profile = profile
        self.label = label or profile          # names the results/ and logs/ folders
        self.p = PROFILES[profile]
        self.epochs = epochs or self.p["epochs"]
        self.dry = dry_run
        self.python = python
        self.data_root = self.root / "data" / profile
        self.results_root = self.root / "results" / self.label
        self.log_root = self.root / "logs" / self.label
        self.master_log = None
        self.failures: list[str] = []
        self.env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

    # -- logging --
    def open_master_log(self):
        if self.dry:
            return
        self.log_root.mkdir(parents=True, exist_ok=True)
        path = self.log_root / f"run_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
        self.master_log = open(path, "a", encoding="utf-8")

    def say(self, msg: str = ""):
        print(msg, flush=True)
        if self.master_log:
            self.master_log.write(msg + "\n")
            self.master_log.flush()

    @staticmethod
    def now() -> str:
        return dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    def dataset_path(self, name: str) -> Path:
        return self.data_root / name / "frequency_extension_dataset.npz"

    def exec(self, cmd: list, log_file: Path) -> int:
        """Run a command, echoing output to the console, the master log and log_file."""
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"===== {self.now()} =====\n")
            proc = subprocess.Popen(cmd, cwd=self.root, env=self.env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
            try:
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    self.say(line)
                    lf.write(line + "\n")
                proc.wait()
            except KeyboardInterrupt:
                proc.kill()
                raise
        return proc.returncode

    # -- data --
    def generate(self, force: bool) -> bool:
        ok = True
        for name, extra in dataset_specs(self.p).items():
            npz = self.dataset_path(name)
            out_dir = npz.parent
            args = ["--out-dir", out_dir] + common_generator_args(self.p) + extra
            args = [str(a) for a in args]
            stamp = out_dir / "generation_command.txt"
            cmd_text = " ".join([GENERATOR] + args)

            if npz.exists() and not force:
                self.say(f"[data] '{name}' already exists -> skipping ({npz})")
                if stamp.exists() and stamp.read_text(encoding="utf-8").strip() != cmd_text:
                    self.say(f"WARNING [data] '{name}' was generated with DIFFERENT settings than the "
                             f"runner now specifies. Use --force-data (or delete {out_dir}) to regenerate.")
                continue

            cmd = [self.python, "-u", str(CODE_DIR / GENERATOR)] + args + (["--force"] if force else [])
            self.say(f"[{self.now()}] [data] generating '{name}'")
            self.say("    " + " ".join(cmd))
            if self.dry:
                continue
            t0 = time.time()
            rc = self.exec(cmd, self.log_root / f"generate_{name}.log")
            if rc != 0 or not npz.exists():
                self.say(f"WARNING [data] generation of '{name}' FAILED (exit code {rc})")
                ok = False
            else:
                stamp.write_text(cmd_text, encoding="utf-8")
                self.say(f"[data] '{name}' done in {time.time() - t0:.0f}s")
        return ok

    # -- training --
    def train(self, wanted: list, rerun: bool):
        done = skipped = 0
        for r in planned_runs(self.p, wanted):
            out_dir = self.results_root / r["experiment"] / r["run"]
            label = f"{r['experiment']}/{r['run']}"
            if (out_dir / "summary.json").exists() and not rerun:
                self.say(f"[skip] {label} already finished")
                skipped += 1
                continue
            train_data = self.dataset_path(r["data"])
            test_data = self.dataset_path("base")
            cmd = [self.python, "-u", str(CODE_DIR / TRAINER), "--data", str(train_data),
                   "--test-data", str(test_data), "--out-dir", str(out_dir), "--seeds"] \
                  + [str(s) for s in r["seeds"]] \
                  + ["--epochs", str(self.epochs), "--reuse-checkpoints"] + r["extra"]
            self.say(f"[{self.now()}] START {label}")
            self.say("    " + " ".join(cmd))
            if self.dry:
                continue
            missing = [str(f) for f in (train_data, test_data) if not f.exists()]
            if missing:
                self.say(f"WARNING [fail] {label}: missing dataset {missing} (run the 'generate' step)")
                self.failures.append(f"{label} (missing data)")
                continue
            if rerun and out_dir.exists():
                shutil.rmtree(out_dir)
            t0 = time.time()
            rc = self.exec(cmd, self.log_root / f"{r['experiment']}_{r['run']}.log")
            if rc != 0 or not (out_dir / "summary.json").exists():
                self.say(f"WARNING [fail] {label} (exit code {rc}) - continuing with the next run")
                self.failures.append(label)
            else:
                done += 1
                self.say(f"[{self.now()}] DONE  {label} in {(time.time() - t0) / 60:.1f} min")
        return done, skipped

    def summarize(self):
        if self.dry:
            return
        self.say("")
        self.say(f"[summary] building tables and figures in {self.results_root / '_summary'}")
        cmd = [self.python, "-u", str(CODE_DIR / SUMMARIZER), "--root", str(self.results_root)]
        rc = self.exec(cmd, self.log_root / "summarize.log")
        if rc != 0:
            self.say("WARNING: the summary step failed (is any run finished? is matplotlib installed?)")


# ----------------------------------------------------------------------------
def parse_only(values) -> list:
    if not values:
        return list(DEFAULT_EXPERIMENTS)
    names = [n for v in values for n in v.split(",") if n]
    bad = [n for n in names if n not in DEFAULT_EXPERIMENTS + OPTIONAL_EXPERIMENTS]
    if bad:
        raise SystemExit(f"Unknown experiment(s): {bad}. Choose from {DEFAULT_EXPERIMENTS + OPTIONAL_EXPERIMENTS}")
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["generate", "train", "all"])
    ap.add_argument("--profile", choices=list(PROFILES), default="standard")
    ap.add_argument("--only", nargs="*", default=None, help="experiments to run (comma or space separated)")
    ap.add_argument("--force-data", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the profile's maximum epochs (e.g. 400 for longer training)")
    ap.add_argument("--label", default=None,
                    help="name for the results/ and logs/ folders (default: the profile name); use it to keep "
                         "a second run, e.g. --epochs 400 --label long400, from colliding with the first")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help="where data/, results/ and logs/ are created (default: repository root)")
    ap.add_argument("--python", default=sys.executable, help="python interpreter for the child processes")
    args = ap.parse_args()

    wanted = parse_only(args.only)
    r = Runner(args.root, args.profile, args.dry_run, args.python, args.label, args.epochs)
    r.open_master_log()
    exit_code = 1
    try:
        r.say(f"[{r.now()}] run_experiments: command={args.command} profile={args.profile}")
        if args.command in ("generate", "all"):
            missing = [n for n in dataset_specs(r.p) if not r.dataset_path(n).exists()]
            if args.command == "generate" or args.force_data or missing:
                if args.command == "all":
                    r.say(("Regenerating all datasets (--force-data)." if args.force_data
                           else f"Missing datasets: {', '.join(missing)}"))
                if not r.generate(args.force_data) and not args.dry_run:
                    r.say("Data generation failed - aborting before training.")
                    return 1
            else:
                r.say("All datasets already exist -> skipping generation.")
        if args.command in ("train", "all"):
            done, skipped = r.train(wanted, args.rerun)
            r.summarize()
            r.say("")
            r.say(f"Finished: {done} trained, {skipped} skipped, {len(r.failures)} failed.")
            for f in r.failures:
                r.say(f"  failed: {f}")
            exit_code = 1 if r.failures else 0
        else:
            exit_code = 0
    except KeyboardInterrupt:
        r.say("\nInterrupted. Re-run the same command to resume (finished runs are skipped).")
        exit_code = 130
    finally:
        r.say(f"[{r.now()}] run_experiments finished with exit code {exit_code}")
        if r.master_log:
            r.master_log.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
