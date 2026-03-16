param(
    [string]$OutDir = "data/synthea_sample"
)

$zipUrl = "https://synthetichealth.github.io/synthea-sample-data/downloads/synthea_sample_data_csv_apr2020.zip"
$zipPath = Join-Path $PSScriptRoot "..\$OutDir\synthea_sample_data_csv_apr2020.zip"
$targetDir = Split-Path $zipPath -Parent

New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
Write-Host "Downloading Synthea sample CSV bundle..."
Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath

$extractDir = Join-Path $targetDir "unzipped"
New-Item -ItemType Directory -Force -Path $extractDir | Out-Null
Write-Host "Extracting to $extractDir ..."
Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

Write-Host "Done. Files are in: $extractDir"
