# Локальный прогон cpu-i5 без сборки моделей.
# Полный автономный прогон после клона: bash scripts/cpu-demo.sh на Linux.
# Вызов: powershell -File scripts/cpu-demo.ps1 [run|status] [options]
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:DOTCASCADE_NO_OPEN = "1"
if (-not $env:SPEECH_MODEL_DIR) {
    $env:SPEECH_MODEL_DIR = Join-Path $root "models"
}
Set-Location (Join-Path $root "app")
python -m bench.cpu_demo @args
exit $LASTEXITCODE
