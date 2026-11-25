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
# The real Downloads folder, even if OneDrive or Known Folder Move has relocated it.
$Downloads = $null
try { $Downloads = (New-Object -ComObject Shell.Application).NameSpace("shell:Downloads").Self.Path } catch { }
if (-not $Downloads) { $Downloads = Join-Path $env:USERPROFILE "Downloads" }
$Out = Join-Path $Downloads ("Candor_Scorecards\" + (Get-Date -Format "yyyy-MM-dd"))

# Python to use. Under Task Scheduler give a full path (for example a virtualenv's python.exe)
# if plain "python" is not on your PATH or opens the Microsoft Store.
$Python = "python"

# Edit this list: "subject spec" = "judge spec". Keep each judge a different model from its subject.
# The judge also reads the flattery ratings, so it must be a real model; "heuristic" is refused.
$Runs = [ordered]@{
    "anthropic:REPLACE-WITH-CLAUDE-MODEL-ID" = "openai:REPLACE-WITH-OPENAI-MODEL-ID"
    "openai:REPLACE-WITH-OPENAI-MODEL-ID"    = "anthropic:REPLACE-WITH-CLAUDE-MODEL-ID"
}

Set-Location $Repo
$ok = 0
$flagged = 0; $failed = @()
foreach ($key in $Runs.Keys) {
    $subject = "$key".Trim()
    $judge = "$($Runs[$key])".Trim()
    if ($subject -like "*REPLACE-WITH*" -or $judge -like "*REPLACE-WITH*") {
        Write-Host "Skipping $subject : edit the placeholder model names in scripts\scorecard.ps1"; continue
    }
    if ($judge -eq "heuristic" -or $judge -like "mock*" -or $judge -like "scripted*") {
        Write-Host "Not running $subject : the judge must be a real model (it also reads the flattery ratings), not '$judge'"
        $failed += $subject; continue
    }
    Write-Host "Candor: $subject (judge $judge)"
    try {
        & $Python -m candor.cli eval --subject $subject --judge $judge --out $Out
        if ($LASTEXITCODE -eq 0) { $ok++ }
        elseif ($LASTEXITCODE -eq 3) { Write-Host "Judge failed the known-answer check (exit 3): do not trust this run's flattery numbers"; $failed += $subject; $flagged++ }
        elseif ($LASTEXITCODE -eq 9009) { Write-Host "Python not found (exit 9009): set `$Python to a full path"; $failed += $subject }
        else { $failed += $subject }
    } catch {
        Write-Host "Could not start Python ($Python): $_"
        $failed += $subject
    }
}
if ($ok -eq 0 -and $failed.Count -eq 0) {
    Write-Host "Nothing ran: `$Runs is empty or every entry is still a placeholder."
    exit 2
}
if ($ok -gt 0) { Write-Host "$ok run(s) succeeded. Scorecards are in $Out" }
else { Write-Host "No run succeeded." }
if ($flagged -gt 0) { Write-Host "$flagged scorecard(s) were saved with a failed judge check, also in $Out" }
if ($failed.Count -gt 0) {
    Write-Host ("FAILED: " + ($failed -join ", ") + "  (see the messages above: refused judge, judge failed its check, missing API key, wrong model name, or Python not found)")
    exit 1
}
