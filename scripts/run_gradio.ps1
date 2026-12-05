[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 7860
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$previousEnvironment = $env:UV_PROJECT_ENVIRONMENT
$previousPort = $env:PORT
$previousHost = $env:GRADIO_SERVER_NAME

Push-Location -LiteralPath $projectRoot
try {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot 'venv'
    $env:PORT = [string]$Port
    $env:GRADIO_SERVER_NAME = '127.0.0.1'
    & uv run --locked --extra web --no-dev python scripts/gradio_app.py
    if ($LASTEXITCODE -ne 0) { throw "Gradio launcher exited with code $LASTEXITCODE." }
} finally {
    $env:UV_PROJECT_ENVIRONMENT = $previousEnvironment
    $env:PORT = $previousPort
    $env:GRADIO_SERVER_NAME = $previousHost
    Pop-Location
}
