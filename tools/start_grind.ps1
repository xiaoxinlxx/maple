param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$GrindArgs
)

# ============================================================
#  start_grind.ps1 - 自动打怪启动器（含提权）
#  无参数：交互选择 干跑 / 实跑
#  有参数：原样透传给 tools/run_grind.py
# ============================================================

$ErrorActionPreference = "Stop"

$scriptPath = $PSCommandPath
if (-not $scriptPath) { $scriptPath = $MyInvocation.MyCommand.Definition }
$root = Split-Path -Parent (Split-Path -Parent $scriptPath)
$py = Join-Path $root ".venv\Scripts\python.exe"
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
try {
    Start-Transcript -Path (Join-Path $logDir ("launcher_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))) -Force | Out-Null
} catch { }

# 去掉 cmd 传参可能带进来的空串/null
$runArgs = @($GrindArgs | Where-Object { $_ -and "$_".Trim() -ne "" })

# ------------------------------------------------------------
#  C-206：预览开关只看 run_grind.py 的解析结果 —— 这里只做"提示"，
#  不自己决定开/关，避免两处各有一套逻辑。
#  传了 --preview / --no-preview 时以 CLI 为准并原样透传；
#  都没传时跟随 config.json 的 "preview"（测试阶段默认 true）。
# ------------------------------------------------------------
$cfgPreview = $true
try {
    $cfgPath = Join-Path $root "config.json"
    if (Test-Path $cfgPath) {
        $cfgObj = Get-Content $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($null -ne $cfgObj.preview) { $cfgPreview = [bool]$cfgObj.preview }
    }
} catch { }

function Get-PreviewText {
    param([string[]]$A)
    if ($A -contains "--preview") { return "开（来源：CLI --preview）" }
    if ($A -contains "--no-preview") { return "关（来源：CLI --no-preview）" }
    $state = if ($cfgPreview) { "开" } else { "关" }
    return "$state（来源：config.json preview=$($cfgPreview.ToString().ToLower())）"
}

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Invoke-Elevated {
    param([string[]]$ArgsToPass)
    $argList = @("-NoProfile", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$scriptPath`"") + $ArgsToPass
    if ($env:GRIND_SKIP_UAC -eq "1") {
        Write-Host "[自检] 需要提权；命令：" -ForegroundColor Cyan
        Write-Host ("       powershell.exe " + ($argList -join " ")) -ForegroundColor Cyan
        exit 0
    }
    Write-Host "[提权] 客户端以管理员运行，脚本必须同级；正在请求 UAC（选账户 -> 是）..." -ForegroundColor Yellow
    try {
        Start-Process -FilePath "powershell.exe" -ArgumentList $argList -Verb RunAs | Out-Null
        Write-Host "[提权] 已在新窗口启动。" -ForegroundColor Green
        exit 0
    } catch {
        Write-Host "[失败] 提权被取消：$($_.Exception.Message)" -ForegroundColor Red
        Write-Host "       也可以：右键此脚本 -> 以管理员身份运行" -ForegroundColor Yellow
        exit 3
    }
}

if (-not (Test-Path $py)) {
    Write-Host "[错误] 找不到 .venv\Scripts\python.exe" -ForegroundColor Red
    exit 2
}

if ($runArgs.Count -eq 0) {
    Write-Host ""
    Write-Host "===== 自动打怪 =====" -ForegroundColor Cyan
    Write-Host ("  实时预览：" + (Get-PreviewText $runArgs)) -ForegroundColor DarkGray
    Write-Host "  1) 干跑 20 秒（不发按键，只看决策）"
    Write-Host "  2) 实跑 10 分钟（需要管理员，F12 急停）"
    Write-Host "  提示：想临时关掉预览就带 --no-preview 启动本脚本（会原样透传）" -ForegroundColor DarkGray
    $choice = Read-Host "请选择 1/2（默认 1）"
    if ($choice -eq "2") {
        $runArgs = @("--seconds", "600")
    } else {
        $runArgs = @("--dry-run", "--seconds", "20")
    }
}

$isDryRun = ($runArgs -contains "--dry-run")
if (-not $isDryRun -and -not (Test-Admin)) {
    Invoke-Elevated -ArgsToPass $runArgs
}

Write-Host ("[启动] " + ($runArgs -join " ")) -ForegroundColor Green
Write-Host ("[预览] " + (Get-PreviewText $runArgs)) -ForegroundColor DarkGray
& $py (Join-Path $root "tools\run_grind.py") @runArgs
exit $LASTEXITCODE
