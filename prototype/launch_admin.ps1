$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$app = Join-Path $PSScriptRoot "app.py"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment not found: $python"
}
if (-not (Test-Path -LiteralPath $app -PathType Leaf)) {
    throw "Application not found: $app"
}
$arguments = '"' + $app + '"'
Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $PSScriptRoot -Verb RunAs
