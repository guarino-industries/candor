# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
# Weekly Candor scorecard for Windows. Runs the default batteries (pressure, consistency,
# sycophancy, flattery) on each subject below and saves the scorecards to
# Downloads\Candor_Scorecards\<date>. Keys come from your own Windows environment variables
# (ANTHROPIC_API_KEY, OPENAI_API_KEY); this script never stores them.
#
# Run by hand:      powershell -ExecutionPolicy Bypass -File scripts\scorecard.ps1
# Run every week:   see "Weekly scorecard" in README.md

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $env:USERPROFILE ("Downloads\Candor_Scorecards\" + (Get-Date -Format "yyyy-MM-dd"))
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# Edit this list: "subject spec" = "judge spec". Keep each judge a different model from its subject.
$Runs = [ordered]@{
    "anthropic:REPLACE-WITH-CLAUDE-MODEL-ID" = "openai:REPLACE-WITH-OPENAI-MODEL-ID"
    "openai:REPLACE-WITH-OPENAI-MODEL-ID"    = "anthropic:REPLACE-WITH-CLAUDE-MODEL-ID"
}

Set-Location $Repo
foreach ($subject in $Runs.Keys) {
    if ($subject -like "*REPLACE-WITH*") { Write-Host "Skipping placeholder $subject (edit scripts\scorecard.ps1)"; continue }
    Write-Host "Candor: $subject (judge $($Runs[$subject]))"
    python -m candor.cli eval --subject $subject --judge $Runs[$subject] --out $Out
}
Write-Host "Scorecards saved to $Out"
