# Локальный просмотр gpu-4090 без сборки моделей.
# Полный автономный прогон после клона: bash scripts/gpu-demo.sh на Linux.
# Вызов: powershell -File scripts/gpu-demo.ps1 [run|status] [options]
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:DOTCASCADE_NO_OPEN = "1"
if (-not $env:SPEECH_MODEL_DIR) {
    $env:SPEECH_MODEL_DIR = Join-Path $root "models"
}
Set-Location (Join-Path $root "app")
python -m bench.gpu_demo @args
exit $LASTEXITCODE
