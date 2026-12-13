# Starts the full free local stack. Run from the repo root:  powershell -File scripts/run-local.ps1
# Uses tools/ (livekit-server, ollama) if present, otherwise whatever is on PATH.
$root = Split-Path $PSScriptRoot -Parent
$lk = if (Test-Path "$root\tools\livekit\livekit-server.exe") { "$root\tools\livekit\livekit-server.exe" } else { "livekit-server" }
$ol = if (Test-Path "$root\tools\ollama\ollama.exe") { "$root\tools\ollama\ollama.exe" } else { "ollama" }
if (Test-Path "$root\tools\ollama-models") { $env:OLLAMA_MODELS = "$root\tools\ollama-models" }

Start-Process $lk -ArgumentList "--dev" -WindowStyle Minimized
Start-Process $ol -ArgumentList "serve" -WindowStyle Minimized
Start-Sleep 4
Start-Process "$root\agent\.venv\Scripts\python.exe" -ArgumentList "agent.py","dev" -WorkingDirectory "$root\agent" -WindowStyle Minimized
Start-Process "cmd" -ArgumentList "/c","npm run dev" -WorkingDirectory "$root\web" -WindowStyle Minimized
Write-Host "Starting... the agent needs ~30 s to load models. Then open http://localhost:3000"
