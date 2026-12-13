# Generates synthetic test audio; no microphone recording or external service.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$projectRoot = Split-Path $PSScriptRoot -Parent
$analysisPath = Join-Path $projectRoot 'Analysis'
New-Item -ItemType Directory -Force -Path $analysisPath | Out-Null
$target = Join-Path $analysisPath 'speech-fixture.wav'
if (Test-Path -LiteralPath $target) { throw 'Fixture already exists; choose a fresh project or use the existing fixture.' }
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SetOutputToWaveFile($target)
    $voice.Speak('Today we are exploring the city. We found a beautiful park and stopped for coffee. This is a local video editing test.')
} finally { $voice.Dispose() }
