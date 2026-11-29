# Fire-and-forget wrapper:
#   1. generate any missing datasets (existing ones are kept)
#   2. run every training experiment (finished runs are skipped, interrupted runs resume)
#   3. build the summary tables and figures
#
# From PowerShell, with the whole console output also piped to a file:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run_everything.ps1 *> run_everything_console.log
# From cmd.exe:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run_everything.ps1 > run_everything_console.log 2>&1
#
# Options:
#   -Profile smoke      tiny pipeline check (do this first!)
#   -Only fairness,nmodes   run only some experiments (fairness, nmodes, cutoff, lcurve)
#   -ForceData          regenerate all datasets
#   -Rerun              delete the selected runs and retrain from scratch
#   -DryRun             print every command without running anything
[CmdletBinding()]
param(
    [ValidateSet('smoke', 'standard')]
    [string]$Profile = 'standard',
    [string[]]$Only = @(),
    [switch]$ForceData,
    [switch]$Rerun,
    [switch]$DryRun
)

Set-Location $PSScriptRoot
. "$PSScriptRoot\experiment_config.ps1" -Profile $Profile
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

# The script keeps its own complete log in addition to any redirect you add on the command line.
$masterLog = Join-Path $LogRoot ("run_everything_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
$transcriptStarted = $false
try { Start-Transcript -Path $masterLog | Out-Null; $transcriptStarted = $true } catch { }

$exitCode = 1
try {
    Write-Host ("[{0}] run_everything: profile = {1}" -f (Get-Date -Format 's'), $Profile)

    # ---- Step 1: data (only if something is missing or -ForceData) ----
    $missing = @($Datasets.Keys | Where-Object { -not (Test-Path (Get-DatasetPath $_)) })
    if ($ForceData -or $missing.Count -gt 0) {
        if ($ForceData) { Write-Host "Regenerating all datasets (-ForceData)." }
        else { Write-Host ("Missing datasets: {0}" -f ($missing -join ', ')) }
        & "$PSScriptRoot\generate_data.ps1" -Profile $Profile -Force:$ForceData -DryRun:$DryRun
        if ($LASTEXITCODE -ne 0) { throw "Data generation failed - aborting before training." }
    }
    else {
        Write-Host "All datasets already exist -> skipping generation."
    }

    # ---- Step 2 + 3: training and summary ----
    & "$PSScriptRoot\train_all.ps1" -Profile $Profile -Only $Only -Rerun:$Rerun -DryRun:$DryRun
    $exitCode = $LASTEXITCODE
}
catch {
    Write-Host "ERROR: $_"
    $exitCode = 1
}
finally {
    Write-Host ("[{0}] run_everything finished with exit code {1}" -f (Get-Date -Format 's'), $exitCode)
    if ($transcriptStarted) { try { Stop-Transcript | Out-Null } catch { } }
}
exit $exitCode
