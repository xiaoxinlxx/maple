@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  启动控制台.cmd  -  本地测试控制台入口（C-241）
rem  · 真实跑需要管理员（Interception 驱动 / UIPI 限制）
rem  · 双击本文件默认以管理员重启；只想干跑可传 /noelev
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "UI=%ROOT%\tools\grind_ui.py"

if not exist "%PY%" (
    echo [错误] 找不到虚拟环境：%PY%
    echo         先执行一次  python -m venv .venv  并安装依赖。
    pause
    exit /b 1
)
if not exist "%UI%" (
    echo [错误] 找不到 %UI%
    pause
    exit /b 1
)

rem ---- 管理员判定（net session 失败=未提权）----
net session >nul 2>&1
if %errorlevel%==0 goto :run

echo [提示] 当前不是管理员权限。
echo        实跑（非干跑）需要 Interception 驱动与 UIPI 提权，否则按键发不出去。
echo        即将以管理员身份重新启动控制台……
echo.
if /i "%~1"=="/noelev" (
    echo [跳过提权] 以当前权限启动（仅建议用于干跑）。
    goto :run
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Start-Process -FilePath '%~f0' -Verb RunAs" >nul 2>&1
if %errorlevel%==0 (
    echo [提权] 已在新窗口启动控制台，本窗口关闭。
    exit /b 0
)
echo [警告] 提权被取消或失败，改为以当前权限启动（只能干跑）。
echo.

:run
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%ROOT%"
"%PY%" "%UI%"
if errorlevel 1 (
    echo.
    echo [退出码 %errorlevel%] 如提示缺少 tkinter，请重装带 tcl/tk 的 Python。
    pause
)
endlocal
