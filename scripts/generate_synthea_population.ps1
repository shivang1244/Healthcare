param(
    [int]$Population = 50000,
    [string]$State = "Massachusetts",
    [string]$OutDir = "data/synthea_generated"
)

$repoDir = Join-Path $PSScriptRoot "..\tools\synthea"
if (-not (Test-Path $repoDir)) {
    git clone https://github.com/synthetichealth/synthea.git $repoDir
}

Push-Location $repoDir
try {
    if (Test-Path ".\run_synthea.bat") {
        .\run_synthea.bat -p $Population --exporter.csv.export=true --exporter.baseDirectory="..\..\$OutDir" "$State"
    } else {
        Write-Error "run_synthea.bat not found. Ensure Java is installed and repo is complete."
    }
}
finally {
    Pop-Location
}

Write-Host "Generated population in $OutDir (if command completed successfully)."
