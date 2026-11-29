# Creates every dataset the experiments need, each in its own folder (the generators write one
# fixed file name per --out-dir). Datasets that already exist are skipped.
#
#   .\generate_data.ps1                      # standard profile
#   .\generate_data.ps1 -Profile smoke       # tiny, pipeline check
#   .\generate_data.ps1 -Force               # regenerate everything
#   .\generate_data.ps1 -DryRun              # print the commands only
#
# NOTE: "exists" means the .npz file is there. If you change a setting in experiment_config.ps1
# the old data is NOT regenerated automatically; this script prints a warning when it can tell
# the settings changed (use -Force, or delete the folder, to regenerate).
[CmdletBinding()]
param(
    [ValidateSet('smoke', 'standard')]
    [string]$Profile = 'standard',
    [switch]$Force,
    [switch]$DryRun
)

Set-Location $PSScriptRoot
. "$PSScriptRoot\experiment_config.ps1" -Profile $Profile
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$failed = 0
foreach ($name in $Datasets.Keys) {
    $spec   = $Datasets[$name]
    $npz    = Get-DatasetPath $name
    $outDir = Join-Path $DataRoot $name
    $stamp  = Join-Path $outDir 'generation_command.txt'

    $genArgs = @($spec.Script, '--out-dir', $outDir) + $CommonGenArgs + $spec.GenArgs
    $cmdText = "$Python $($genArgs -join ' ')"

    if ((Test-Path $npz) -and -not $Force) {
        Write-Host "[data] '$name' already exists -> skipping ($npz)"
        if ((Test-Path $stamp) -and ((Get-Content -Path $stamp -Raw).Trim() -ne $cmdText)) {
            Write-Warning "[data] '$name' was generated with DIFFERENT settings than experiment_config.ps1 now specifies. Use -Force (or delete $outDir) to regenerate."
        }
        continue
    }

    if ($Force) { $genArgs += '--force' }

    Write-Host ("[{0}] [data] generating '{1}' with {2}" -f (Get-Date -Format 's'), $name, $spec.Script)
    Write-Host "    $Python $($genArgs -join ' ')"
    if ($DryRun) { continue }

    $log = Join-Path $LogRoot "generate_$name.log"
    $sw  = [System.Diagnostics.Stopwatch]::StartNew()
    & $Python -u @genArgs 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-Content -Path $log -Value $line -Encoding UTF8
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $npz)) {
        Write-Warning "[data] generation of '$name' FAILED (exit code $LASTEXITCODE)"
        $failed++
    }
    else {
        Set-Content -Path $stamp -Value $cmdText -Encoding UTF8
        Write-Host ("[data] '{0}' done in {1:N0}s" -f $name, $sw.Elapsed.TotalSeconds)
    }
}

if ($failed -gt 0) { Write-Host "$failed dataset(s) failed."; exit 1 }
Write-Host "[data] all datasets present."
exit 0
