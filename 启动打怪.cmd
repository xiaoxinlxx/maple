@echo off
rem ============================================================
rem  Auto-grind launcher (ASCII only on purpose: cmd.exe reads
rem  .cmd files in the OEM codepage, so non-ASCII here breaks).
rem
rem    start            -> dry-run 20s (no keys sent)
rem    start --seconds 120        -> real run, F12 to stop
rem    start --attack-key w       -> override attack key
rem ============================================================
setlocal
cd /d "%~dp0"
chcp 65001 >nul 2>&1
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

set "PS=powershell"
where pwsh >nul 2>&1 && set "PS=pwsh"

"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start_grind.ps1" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] launcher exit code %RC%
)
pause
exit /b %RC%
