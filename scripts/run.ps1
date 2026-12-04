# Local cascade: page :8765, speech.cpp :8091 on RTX 3060, llama.cpp :8092.
# Uses the models junction. Stops the servers this script started when the page exits.

$ErrorActionPreference = "Stop"

$root   = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root "models"
$out    = Join-Path $root "out"
$gguf   = Join-Path $models "Qwen3-4B-Q4_K_M.gguf"
$ggufUrl = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
$ggufBytes = 2497280256
$speech = "C:\Users\User\PycharmProjects\DotMoroz\tools\speech\speech.exe"
$llama  = "C:\Users\User\PycharmProjects\DotMoroz\tools\llama\llama-server.exe"
$python = "C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe"

$env:SPEECH_MODEL_DIR = $models
if (-not (Test-Path -LiteralPath $models)) {
    throw "Missing models directory (expected a junction): $models"
}
New-Item -ItemType Directory -Force -Path $out | Out-Null

foreach ($tool in @($speech, $llama, $python)) {
    if (-not (Test-Path -LiteralPath $tool)) { throw "Missing file: $tool" }
}

function Test-PortOpen {
    param([int]$Port)
    $probe = New-Object System.Net.Sockets.TcpClient
    try {
        $probe.Connect("127.0.0.1", $Port)
        return $true
    } catch {
        return $false
    } finally {
        $probe.Dispose()
    }
}

function Wait-Http {
    param([string]$Url, [string]$Name, [int]$TimeoutSec = 600)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $res = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5
            if ($res.StatusCode -ge 200 -and $res.StatusCode -lt 500) { return }
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    throw "$Name did not answer $Url within $TimeoutSec s. See logs in out\."
}

foreach ($port in 8091, 8092, 8765) {
    if (Test-PortOpen $port) {
        throw "Port $port is already taken. Close the previous run and try again."
    }
}

Write-Host "Speech models..."
& $speech pull silero-vad qwen3-asr-0.6b qwen3-tts-1.7b:q6_k
if ($LASTEXITCODE -ne 0) { throw "speech pull failed" }

if (-not (Test-Path -LiteralPath $gguf) -or (Get-Item -LiteralPath $gguf).Length -ne $ggufBytes) {
    Write-Host "Downloading Qwen3-4B Q4_K_M..."
    curl.exe -L -C - --retry 3 --retry-all-errors -o $gguf $ggufUrl
    if ($LASTEXITCODE -ne 0) { throw "GGUF download failed" }
}
if ((Get-Item -LiteralPath $gguf).Length -ne $ggufBytes) {
    throw "GGUF size is $((Get-Item -LiteralPath $gguf).Length), expected $ggufBytes"
}

$speechLog = Join-Path $out "speech.log"
$speechErr = Join-Path $out "speech.err.log"
$llamaLog  = Join-Path $out "llama.log"
$llamaErr  = Join-Path $out "llama.err.log"
Remove-Item $speechLog, $speechErr, $llamaLog, $llamaErr -ErrorAction SilentlyContinue

Write-Host "speech.cpp on Vulkan1 (RTX 3060)..."
$speechProc = Start-Process -FilePath $speech -PassThru -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput $speechLog -RedirectStandardError $speechErr -ArgumentList @(
    "serve", "qwen3-tts-1.7b:q6_k", "qwen3-asr-0.6b", "silero-vad",
    "--device", "Vulkan1",
    "--host", "127.0.0.1", "--port", "8091"
)
Wait-Http -Url "http://127.0.0.1:8091/health" -Name "speech.cpp"

# Speech is already on the GPU. --fit puts as many Qwen3-4B layers as still fit on the same RTX.
# Vulkan0 is Intel Iris Xe, so the device is pinned to Vulkan1. Reasoning is off for a short spoken reply.
Write-Host "llama.cpp: Qwen3-4B on the VRAM left on the RTX 3060..."
$llamaProc = Start-Process -FilePath $llama -PassThru -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput $llamaLog -RedirectStandardError $llamaErr -ArgumentList @(
    "-m", $gguf,
    "--host", "127.0.0.1", "--port", "8092",
    "--device", "Vulkan1",
    "-ngl", "99",
    "--fit", "on",
    "--fit-target", "640",
    "--fit-ctx", "2048",
    "-c", "2048",
    "-t", "8",
    "--reasoning", "off",
    "--flash-attn", "auto"
)

try {
    Wait-Http -Url "http://127.0.0.1:8092/health" -Name "llama-server" -TimeoutSec 180
} catch {
    Write-Host "GPU fit failed. Retrying the text model on CPU."
    if (-not $llamaProc.HasExited) { Stop-Process -Id $llamaProc.Id -Force }
    Start-Sleep -Seconds 2
    Remove-Item $llamaLog, $llamaErr -ErrorAction SilentlyContinue
    $llamaProc = Start-Process -FilePath $llama -PassThru -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput $llamaLog -RedirectStandardError $llamaErr -ArgumentList @(
        "-m", $gguf,
        "--host", "127.0.0.1", "--port", "8092",
        "-ngl", "0",
        "-c", "2048",
        "-t", "8",
        "--reasoning", "off"
    )
    Wait-Http -Url "http://127.0.0.1:8092/health" -Name "llama-server CPU"
}

Write-Host "GigaAM..."
& $python -c "import gigaam"
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install -r (Join-Path $root "app\requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "gigaam install failed" }
}

Write-Host "Silero v5..."
& $python -c "import sys; sys.path.insert(0, sys.argv[1]); from silero_voice import ensure_model; print(ensure_model())" (Join-Path $root "app")
if ($LASTEXITCODE -ne 0) { throw "Silero v5 package is missing" }

Write-Host "Page: http://127.0.0.1:8765/"
try {
    & $python (Join-Path $root "app\server.py")
} finally {
    foreach ($proc in @($speechProc, $llamaProc)) {
        if ($proc -and -not $proc.HasExited) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
