# Демо-прогон cpu-i5 после клона. Вызов: powershell -File scripts\cpu-demo.ps1 [run|status]
Set-Location (Join-Path $PSScriptRoot "..\app")
python -m bench.cpu_demo @args
exit $LASTEXITCODE
