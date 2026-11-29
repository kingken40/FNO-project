# Runs every Person-2 training experiment on already-generated data, then builds the
# summary tables/figures. Safe to re-run: finished runs (those with a summary.json) are
# skipped, and a run that was interrupted resumes from its saved checkpoints.
#
# Experiments, in priority order (core first, optional last):
#   fairness  #9 + #12  training recipes (paper / long patience / lr decay) x seeds, low vs aug
#   augdesign           two augmentation designs, size-matched: mixed (v3) vs additive (v4),
#                       plus low-only controls at N and 1.5 N samples
#   nmodes    #8        n_modes 16 / 30 / 100
#   cutoff    #7        training cutoff Ku_max 8 / 16 / 24 / 32
#   lcurve    #5        training-set size learning curve
#
#   .\train_all.ps1                               # everything
#   .\train_all.ps1 -Only fairness,nmodes         # just those experiments
#   .\train_all.ps1 -Rerun                        # delete selected runs and retrain from scratch
#   .\train_all.ps1 -DryRun                       # print the commands only
#   .\train_all.ps1 -Profile smoke                # tiny pipeline check
[CmdletBinding()]
param(
    [ValidateSet('smoke', 'standard')]
    [string]$Profile = 'standard',
    [string[]]$Only = @(),
    [switch]$Rerun,
    [switch]$DryRun
)

Set-Location $PSScriptRoot
. "$PSScriptRoot\experiment_config.ps1" -Profile $Profile
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
New-Item -ItemType Directory -Force -Path $ResultsRoot | Out-Null

# "-File x.ps1 -Only a,b" can arrive as the single string "a,b"; normalise.
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ -ne '' })

$script:Failures = @()
$script:Done     = 0
$script:Skipped  = 0

function Test-Wanted([string]$Experiment) {
    return ($Only.Count -eq 0) -or ($Only -contains $Experiment)
}

function Invoke-TrainRun {
    param(
        [string]$Experiment,
        [string]$Run,
        [string]$TrainData,
        [string]$TestData,
        [object[]]$Seeds,
        [object[]]$Extra
    )
    $outDir = Join-Path (Join-Path $ResultsRoot $Experiment) $Run

    if ((Test-Path (Join-Path $outDir 'summary.json')) -and -not $Rerun) {
        Write-Host "[skip] $Experiment/$Run already finished"
        $script:Skipped++
        return
    }
    $pyArgs = @($TrainScript, '--data', $TrainData, '--test-data', $TestData,
                '--out-dir', $outDir, '--seeds') + $Seeds +
              @('--epochs', $Epochs, '--reuse-checkpoints') + $Extra

    Write-Host ("[{0}] START {1}/{2}" -f (Get-Date -Format 's'), $Experiment, $Run)
    Write-Host "    $Python $($pyArgs -join ' ')"
    if ($DryRun) { return }

    foreach ($f in @($TrainData, $TestData)) {
        if (-not (Test-Path $f)) {
            Write-Warning "[fail] $Experiment/$Run : missing dataset $f (run generate_data.ps1)"
            $script:Failures += "$Experiment/$Run (missing data)"
            return
        }
    }

    if ($Rerun -and (Test-Path $outDir)) { Remove-Item -Recurse -Force $outDir }
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null

    $log = Join-Path $LogRoot ("{0}_{1}.log" -f $Experiment, $Run)
    Add-Content -Path $log -Value ("===== {0} =====" -f (Get-Date -Format 's')) -Encoding UTF8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()

    & $Python -u @pyArgs 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-Content -Path $log -Value $line -Encoding UTF8
    }

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $outDir 'summary.json'))) {
        Write-Warning "[fail] $Experiment/$Run (exit code $LASTEXITCODE) - continuing with the next run"
        $script:Failures += "$Experiment/$Run"
    }
    else {
        $script:Done++
        Write-Host ("[{0}] DONE  {1}/{2} in {3:N1} min" -f (Get-Date -Format 's'), $Experiment, $Run, $sw.Elapsed.TotalMinutes)
    }
}

$base = Get-DatasetPath 'base'
$sizeArgs = @('--train-subset', $MainTrainSize, '--n-modes', $NModesDefault)

# ---- #9 + #12: fair training comparison, multiple seeds (CORE) ----
if (Test-Wanted 'fairness') {
    Invoke-TrainRun 'fairness' 'paper'         $base $base $SeedsMain ($sizeArgs + $RecipePaper)
    Invoke-TrainRun 'fairness' 'long_patience' $base $base $SeedsMain ($sizeArgs + $RecipeLongPatience)
    Invoke-TrainRun 'fairness' 'lr_decay'      $base $base $SeedsMain ($sizeArgs + $RecipeLrDecay)
}

# ---- Augmentation design: mixed pool (v3) vs low + additional samples (v4) ----
# Size-matched: the additive set (N low + N/2 extras) has 1.5 N samples, so the mixed set uses
# 1.5 N and a low-only control at 1.5 N is included. Tests always come from 'base'.
if (Test-Wanted 'augdesign') {
    $designArgs = @('--n-modes', $NModesDefault) + $SweepRecipe
    Invoke-TrainRun 'augdesign' 'low_N'        $base $base $SeedsSweep ($designArgs + @('--tags', 'low', '--train-subset', $MainTrainSize))
    Invoke-TrainRun 'augdesign' 'low_1p5N'     $base $base $SeedsSweep ($designArgs + @('--tags', 'low', '--train-subset', $MixedSize))
    Invoke-TrainRun 'augdesign' 'aug_mixed'    (Get-DatasetPath 'aug_mixed')    $base $SeedsSweep ($designArgs + @('--tags', 'aug', '--train-subset', $MixedSize))
    Invoke-TrainRun 'augdesign' 'aug_additive' (Get-DatasetPath 'aug_additive') $base $SeedsSweep ($designArgs + @('--tags', 'aug', '--train-subset', $MainTrainSize))
}

# ---- #8: n_modes sweep ----
if (Test-Wanted 'nmodes') {
    foreach ($m in $NModesSweep) {
        $extra = @('--train-subset', $MainTrainSize, '--n-modes', $m) + $SweepRecipe
        Invoke-TrainRun 'nmodes' "m$m" $base $base $SeedsSweep $extra
    }
}

# ---- #7: training-cutoff sweep (every model is scored on the base test splits) ----
if (Test-Wanted 'cutoff') {
    foreach ($k in $CutoffValues) {
        $name = 'K{0:D2}' -f $k
        if ($k -eq 8) {
            $trainData = $base; $tag = 'low'          # the low-only model IS the Ku_max=8 point
        }
        elseif ($k -eq 24) {
            $trainData = $base; $tag = 'aug'          # base augmented set has Ku_max=24
        }
        else {
            $trainData = Get-DatasetPath "K$k"; $tag = 'aug'
        }
        $extra = $sizeArgs + @('--tags', $tag) + $SweepRecipe
        Invoke-TrainRun 'cutoff' $name $trainData $base $SeedsSweep $extra
    }
}

# ---- #5: learning curve ----
if (Test-Wanted 'lcurve') {
    foreach ($n in $LCurveSizes) {
        $name  = 'N{0:D4}' -f $n
        $extra = @('--train-subset', $n, '--n-modes', $NModesDefault) + $SweepRecipe
        Invoke-TrainRun 'lcurve' $name $base $base $SeedsLCurve $extra
    }
}

# ---- Summary tables + figures ----
if (-not $DryRun) {
    Write-Host ""
    Write-Host "[summary] building tables and figures in $ResultsRoot\_summary"
    & $Python -u $SummarizeScript --root $ResultsRoot 2>&1 | ForEach-Object {
        Write-Host "$_"
        Add-Content -Path (Join-Path $LogRoot 'summarize.log') -Value "$_" -Encoding UTF8
    }
}

Write-Host ""
Write-Host ("Finished: {0} trained, {1} skipped, {2} failed." -f $script:Done, $script:Skipped, $script:Failures.Count)
if ($script:Failures.Count -gt 0) {
    Write-Host "Failed runs:"
    $script:Failures | ForEach-Object { Write-Host "  $_" }
    exit 1
}
exit 0
