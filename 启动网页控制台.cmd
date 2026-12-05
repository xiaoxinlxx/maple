@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  启动网页控制台.cmd  -  本地 Web 控制台入口（C-255）
rem  · 只读浏览不需要管理员；要在网页里点「开始运行」做真实操作才需要
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "SRV=%ROOT%\web\server.py"
set "PORT=8765"

if not exist "%PY%" (
    echo [错误] 找不到虚拟环境：%PY%
    pause
    exit /b 1
)
if not exist "%SRV%" (
    echo [错误] 找不到 %SRV%
    pause
    exit /b 1
)

rem ---- 已在运行就只打开浏览器 ----
netstat -ano | findstr /R /C:"127.0.0.1:%PORT% .*LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [提示] 端口 %PORT% 已在监听，直接打开浏览器。
    start "" "http://127.0.0.1:%PORT%/"
    exit /b 0
)

net session >nul 2>&1
if not %errorlevel%==0 (
    echo [提示] 当前不是管理员：可以正常浏览与试运行，
    echo        但网页里点「开始运行」做真实按键操作会被系统拦下。
    echo        如需实跑，请右键本文件 -^> 以管理员身份运行。
    echo.
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%ROOT%"

echo [启动] 本地 Web 控制台 → http://127.0.0.1:%PORT%/
echo        关闭这个窗口即停止服务。
start "" "http://127.0.0.1:%PORT%/"
"%PY%" "%SRV%" --port %PORT%

if errorlevel 1 (
    echo.
    echo [退出码 %errorlevel%] 检查端口是否被占用，或改用 --port 8766。
    pause
)
endlocal
