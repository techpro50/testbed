<#
.SYNOPSIS
    Check a Windows 11 + NVIDIA laptop and prepare local Ollama models.

.DESCRIPTION
    Confirms nvidia-smi and ollama are available, optionally pulls a starter
    chat model plus nomic-embed-text, and builds the custom architect model
    from modelfiles/Modelfile.architect. Use -DryRun to print commands first.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1 -DryRun

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1 -Model llama3.2:3b
#>
[CmdletBinding()]
param(
    [string]$Model = "qwen2.5:7b-instruct-q4_K_M",
    [string]$EmbedModel = "nomic-embed-text",
    [string]$CustomName = "architect",
    [switch]$SkipPull,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Modelfile = Join-Path $ProjectRoot "modelfiles\Modelfile.architect"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @()
    )
    $rendered = @($FilePath) + $ArgumentList -join " "
    if ($DryRun) {
        Write-Host "[dry-run] $rendered"
        return
    }
    Write-Host $rendered
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $rendered"
    }
}

Write-Host "Ollama local LLM setup for Windows 11"
Write-Host "Project: $ProjectRoot"
if ($DryRun) {
    Write-Host "Dry run: commands will be printed and not executed." -ForegroundColor Yellow
}

Write-Step "Checking NVIDIA GPU"
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidia) {
    throw "nvidia-smi was not found. Install the NVIDIA Game Ready / Studio driver, then reopen PowerShell."
}
Invoke-Checked -FilePath "nvidia-smi"

Write-Step "Checking Ollama"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    throw "ollama was not found. Install it from https://ollama.com/download/windows and reopen PowerShell."
}
Invoke-Checked -FilePath "ollama" -ArgumentList @("--version")

if (-not (Test-Path -LiteralPath $Modelfile)) {
    throw "Modelfile not found: $Modelfile"
}

if (-not $SkipPull) {
    Write-Step "Pulling starter models"
    Invoke-Checked -FilePath "ollama" -ArgumentList @("pull", $Model)
    Invoke-Checked -FilePath "ollama" -ArgumentList @("pull", $EmbedModel)
}

Write-Step "Creating custom model '$CustomName'"
Invoke-Checked -FilePath "ollama" -ArgumentList @("create", $CustomName, "-f", $Modelfile)

Write-Step "Confirming GPU offload"
Write-Host "After a short chat, run these in another terminal:"
Write-Host "  nvidia-smi"
Write-Host "  ollama ps"
Write-Host "PROCESSOR should show GPU, and nvidia-smi should list an ollama process."
Write-Host ""
Write-Host "Next:"
Write-Host "  ollama run $CustomName"
Write-Host "  python -m ollama_local_llm chat"
Write-Host "  python -m ollama_local_llm recommend --vram-gb 8"
