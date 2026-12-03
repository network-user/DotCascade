# Офлайн-прогон звонка для статьи. Модели сам не качает и сервер не арендует.
# Запуск из корня репозитория:
#   powershell -File scripts\bench.ps1 list
#   powershell -File scripts\bench.ps1 gpu-plan
#   powershell -File scripts\bench.ps1 run --profile local --turns <папка WAV> --out out\bench\local

Set-Location (Join-Path $PSScriptRoot "..\app")
python -m bench @args
exit $LASTEXITCODE
