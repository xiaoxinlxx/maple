@echo off
chcp 65001 >nul
title 同步项目到 GitHub
cd /d "%~dp0"
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo 提示：首次运行会弹出记事本，把 GitHub token 粘进去保存关闭即可。
echo.
"%PY%" "%~dp0tools\sync_github.py" %*
echo.
pause
