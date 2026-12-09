[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Assert-ExitCode([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Test-HttpEndpoint([string]$Uri) {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri $Uri -TimeoutSec 3
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

foreach ($commandName in @('python', 'node', 'npm.cmd')) {
    if (-not (Get-Command $commandName -ErrorAction SilentlyContinue)) {
        throw "Required command '$commandName' was not found. Install Python 3.10+ and Node.js/npm."
    }
}

$pythonVersionOutput = & python --version 2>&1
if ($LASTEXITCODE -ne 0 -or $pythonVersionOutput -notmatch 'Python\s+(\d+)\.(\d+)') {
    throw "Could not determine Python version: $pythonVersionOutput"
}
if ([int]$Matches[1] -lt 3 -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -lt 10)) {
    throw "Python 3.10 or newer is required; found $pythonVersionOutput."
}
if ([int]$Matches[1] -gt 3 -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -gt 12)) {
    throw "Python 3.10 through 3.12 is supported by the current backend dependencies; found $pythonVersionOutput."
}

$nodeVersionOutput = & node --version
Assert-ExitCode 'Checking Node.js'
$npmVersionOutput = & npm.cmd --version
Assert-ExitCode 'Checking npm'
Write-Host "Using $pythonVersionOutput, Node.js $nodeVersionOutput, npm $npmVersionOutput."

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    & python -m venv (Join-Path $root '.venv')
    Assert-ExitCode 'Creating Python virtual environment'
}
& $venvPython -m pip install --upgrade pip
Assert-ExitCode 'Upgrading pip'
& $venvPython -m pip install -r (Join-Path $root 'requirements.txt')
Assert-ExitCode 'Installing backend dependencies'

$frontend = Join-Path $root 'Mindcare_Frontend'
Push-Location $frontend
try {
    & npm.cmd install
    Assert-ExitCode 'Installing frontend dependencies'
}
finally {
    Pop-Location
}

foreach ($environmentFile in @(
    @{ Example = 'backend\.env.example'; Local = 'backend\.env' },
    @{ Example = 'Mindcare_Frontend\.env.example'; Local = 'Mindcare_Frontend\.env' }
)) {
    $examplePath = Join-Path $root $environmentFile.Example
    $localPath = Join-Path $root $environmentFile.Local
    if ((Test-Path -LiteralPath $examplePath) -and -not (Test-Path -LiteralPath $localPath)) {
        Copy-Item -LiteralPath $examplePath -Destination $localPath
        Write-Host "Created $($environmentFile.Local) from its example."
    }
}
Write-Host 'Review backend\.env and Mindcare_Frontend\.env. GEMINI_API_KEY is optional; set it only to enable the hosted companion integration.'

if (Get-Command git -ErrorAction SilentlyContinue) {
    & git lfs version *> $null
    if ($LASTEXITCODE -eq 0) {
        & git lfs pull
        Assert-ExitCode 'Fetching Git LFS model artifacts'
    }
}

$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '2'
$modelSmoke = @'
from backend.model_paths import ModelPaths

paths = ModelPaths()
required = {
    "vision ConvNeXt ONNX": (paths.vision_convnext, 1_000_000),
    "text disorder ONNX": (paths.text_disorder_onnx, 1_000_000),
    "audio fusion ONNX": (paths.audio_fusion, 1_000),
    "fusion gate ONNX": (paths.fusion_gate, 1_000),
}
missing = [
    f"{label}: {path}"
    for label, (path, minimum_size) in required.items()
    if not path.is_file() or path.stat().st_size < minimum_size
]
if missing:
    raise SystemExit("Required model artifacts are missing or still LFS pointers:\n" + "\n".join(missing))
print(f"Verified {len(required)} model artifacts under {paths.root}.")
'@
& $venvPython -c $modelSmoke
Assert-ExitCode 'Checking model artifacts'

Push-Location (Join-Path $root 'backend')
try {
    & $venvPython -c "import app; print('Flask backend import smoke check passed.')"
    Assert-ExitCode 'Importing Flask backend'
}
finally {
    Pop-Location
}

$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '2'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'

if (-not (Test-TcpPort 5000)) {
    Start-Process -FilePath $venvPython `
        -ArgumentList @('backend\app.py') `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logs "backend-$stamp.log") `
        -RedirectStandardError (Join-Path $logs "backend-$stamp.err.log") `
        -PassThru | Out-Null
}
if (-not (Test-TcpPort 3000)) {
    Start-Process -FilePath $env:ComSpec `
        -ArgumentList @('/c', 'npm.cmd run dev -- --host 127.0.0.1') `
        -WorkingDirectory $frontend `
        -RedirectStandardOutput (Join-Path $logs "frontend-$stamp.log") `
        -RedirectStandardError (Join-Path $logs "frontend-$stamp.err.log") `
        -PassThru | Out-Null
}

$deadline = (Get-Date).AddSeconds(45)
do {
    $backendReady = Test-HttpEndpoint 'http://127.0.0.1:5000/api/health'
    $frontendReady = Test-HttpEndpoint 'http://127.0.0.1:3000/'
    if ($backendReady -and $frontendReady) { break }
    Start-Sleep -Seconds 1
} while ((Get-Date) -lt $deadline)

if (-not $backendReady -or -not $frontendReady) {
    throw "Startup timed out. Check logs in $logs (backend port 5000, frontend port 3000)."
}

Write-Host ''
Write-Host 'MindCare is running:'
Write-Host '  Patient Portal:    http://localhost:3000/'
Write-Host '  Counsellor Portal: http://localhost:3000/counsellor/portal'
Write-Host '  Flask API:         http://localhost:5000/api/health'
Write-Host "Logs: $logs"
