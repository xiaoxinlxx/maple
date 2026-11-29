@echo off
rem ============================================================
rem  Install Interception keyboard driver (requires admin + reboot)
rem  ASCII only: cmd.exe parses .cmd in OEM codepage.
rem ============================================================
setlocal
cd /d "%~dp0"

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo [UAC] Requesting administrator privileges...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "EXE=%~dp0drivers\install-interception.exe"
if not exist "%EXE%" (
    echo [ERROR] not found: %EXE%
    pause
    exit /b 1
)

echo [1/2] Installing driver...
"%EXE%" /install
echo.
echo [2/2] Result code: %ERRORLEVEL%
echo.
echo If install succeeded, REBOOT is required before the driver works.
echo After reboot, run:  .venv\Scripts\python.exe tools\check_interception.py
pause