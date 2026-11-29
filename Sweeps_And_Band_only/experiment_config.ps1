# Shared settings for generate_data.ps1, train_all.ps1 and run_everything.ps1.
# Dot-sourced by those scripts:   . .\experiment_config.ps1 -Profile standard
#
# EDIT THE "dataset settings" BLOCK TO MATCH THE TEAM'S AGREED DATASET
# (grid size, solver refinement, CFL, T, seed). Everything else is Person-2 specific.
param(
    [ValidateSet('smoke', 'standard')]
    [string]$Profile = 'standard'
)

# ---- Make Python <-> PowerShell output UTF-8 (the results table contains "±") ----
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

# ---- Programs / files (all expected in the same folder as these scripts) ----
$Python          = 'python'          # use 'py' if 'python' is not on PATH
# Two generators exist:
#   v3 = "mixed" augmentation: train_aug has the SAME size as train_low, Ku uniform over 1-24.
#   v4 = "additive" augmentation (teammate's): train_aug = ALL of train_low + extra Ku 9-24 samples.
# $GeneratorScript is the TEAM's generator, used for 'base' (shared tests + low pool) and the
# cutoff sweep. The 'augdesign' experiment always generates one dataset with each generator.
# All command-line flags used below exist in both.
$GeneratorV3     = 'fno_frequency_dataset_v3.py'
$GeneratorV4     = 'fno_frequency_dataset_v4_band_only.py'
$GeneratorScript = $GeneratorV3
$TrainScript     = 'train_fno_frequency_v3_person2.py'
$SummarizeScript = 'summarize_results.py'

# ---- Output folders (separate per profile so a smoke test never mixes with real runs) ----
$DataRoot    = "data_$Profile"
$ResultsRoot = "results_$Profile"
$LogRoot     = "logs_$Profile"

# ---- Dataset settings: MUST match the team's agreed dataset ----
$NPoints      = 512
$SolverRefine = 4
$Cfl          = 0.8
$FinalTime    = 1.0
$Kc           = 2
$WaveAmp      = 0.15
$DataSeed     = 2026

# ---- Size / length settings per profile ----
if ($Profile -eq 'smoke') {
    # Pipeline check only: finishes in a few minutes, results are meaningless.
    $PoolSize      = 48      # training samples generated in the base dataset (pool for learning curve)
    $MainTrainSize = 32      # training samples used by every non-learning-curve experiment
    $NVal          = 16
    $NTest         = 16
    $Epochs        = 2
    $SeedsMain     = @(2026)
    $SeedsSweep    = @(2026)
    $SeedsLCurve   = @(2026)
    $LCurveSizes   = @(8, 16, 32, 48)
}
else {
    $PoolSize      = 4000
    $MainTrainSize = 1000
    $NVal          = 300
    $NTest         = 500
    $Epochs        = 100
    $SeedsMain     = @(2026, 2027, 2028)   # task #9 + #12 (core)
    $SeedsSweep    = @(2026, 2027)         # tasks #8 and #7
    $SeedsLCurve   = @(2026)               # task #5 (largest sizes are slow)
    $LCurveSizes   = @(500, 1000, 2000, 4000)   # must be <= $PoolSize
}

# Size-matched total for the augmentation-design comparison: the additive design with N low
# samples gets N/2 extras (N * 1.5 total), so the mixed design and a low-only control use 1.5 N.
$MixedSize = [int][Math]::Round($MainTrainSize * 1.5)

# ---- Experiment definitions ----
$NModesDefault = 16                 # paper-style; neuralop keeps n_modes//2+1 rFFT modes
$NModesSweep   = @(16, 30, 100)     # task #8
$CutoffValues  = @(8, 16, 24, 32)   # task #7: 8 = low-only model, 24 = base augmented set

# Training recipes (task #9). "paper" = constant lr 1e-3, patience 10.
$RecipePaper        = @('--patience', '10')
$RecipeLongPatience = @('--patience', '30')
$RecipeLrDecay      = @('--scheduler', 'plateau', '--lr-factor', '0.5', '--lr-patience', '5', '--patience', '30')

# Recipe used by the sweeps (#8, #7, #5). Change this after you see the fairness results.
$SweepRecipe = $RecipeLrDecay

# ---- Datasets to generate ----
# The generators write ONE fixed file name per --out-dir, so every distinct dataset below lives in
# its own folder: <DataRoot>\<name>\frequency_extension_dataset.npz. Each entry says which
# generator script makes it and which extra arguments it gets.
#   base          shared test splits + low pool (+ the team generator's train_aug)
#   K<k>          augmented sets with a different cutoff (cutoff sweep); only train/val are used
#   aug_mixed     v3 mixed design, $MixedSize samples        (augdesign experiment)
#   aug_additive  v4 additive design, N low + N/2 extras      (augdesign experiment)
# Tests always come from 'base', so the other datasets use --n-test 1.
$CommonGenArgs = @(
    '--n-points', $NPoints, '--solver-refine', $SolverRefine, '--cfl', $Cfl,
    '--final-time', $FinalTime, '--kc', $Kc, '--wave-speed-amplitude', $WaveAmp,
    '--seed', $DataSeed, '--n-validation', $NVal
)
$Datasets = [ordered]@{}
$Datasets['base'] = @{ Script = $GeneratorScript; GenArgs = @('--n-train', $PoolSize, '--n-test', $NTest) }
foreach ($k in $CutoffValues) {
    if ($k -eq 8 -or $k -eq 24) { continue }   # served by the base dataset
    $highMin = [Math]::Max(32, $k + 1)         # generator requires high-ku-min > moderate-ku-max
    $Datasets["K$k"] = @{ Script = $GeneratorScript
                          GenArgs = @('--n-train', $MainTrainSize, '--n-test', 1,
                                      '--moderate-ku-max', $k, '--high-ku-min', $highMin) }
}
$Datasets['aug_mixed']    = @{ Script = $GeneratorV3; GenArgs = @('--n-train', $MixedSize, '--n-test', 1) }
$Datasets['aug_additive'] = @{ Script = $GeneratorV4; GenArgs = @('--n-train', $MainTrainSize, '--n-test', 1) }

function Get-DatasetPath([string]$Name) {
    return (Join-Path (Join-Path $DataRoot $Name) 'frequency_extension_dataset.npz')
}
