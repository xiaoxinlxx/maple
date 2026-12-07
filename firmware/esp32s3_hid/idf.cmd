@echo off
rem ============================================================================
rem  ESP-IDF wrapper for the ESP32-S3 HID bridge firmware.
rem  ASCII only on purpose: cmd.exe parses .cmd as the OEM codepage (C-54).
rem
rem  Usage:
rem      idf.cmd set-target esp32s3
rem      idf.cmd build
rem      idf.cmd -p COM3 -b 921600 flash
rem      idf.cmd -p COM3 monitor
rem
rem  IDF_PATH / IDF_TOOLS_PATH are honoured when already set; otherwise fall back
rem  to the Espressif installer default (C:\Espressif). Version dirs are globbed.
rem ============================================================================
setlocal

if "%IDF_TOOLS_PATH%"=="" set "IDF_TOOLS_PATH=C:\Espressif"
if "%IDF_PATH%"=="" for /d %%D in ("%IDF_TOOLS_PATH%\frameworks\esp-idf-*") do set "IDF_PATH=%%D"

if not exist "%IDF_PATH%\export.bat" goto :no_idf

set "GITDIR="
set "PYDIR="
for /f "delims=" %%D in ('dir /b /ad "%IDF_TOOLS_PATH%\tools\idf-git" 2^>nul') do set "GITDIR=%IDF_TOOLS_PATH%\tools\idf-git\%%D\cmd"
for /f "delims=" %%D in ('dir /b /ad "%IDF_TOOLS_PATH%\python_env" 2^>nul') do set "PYDIR=%IDF_TOOLS_PATH%\python_env\%%D\Scripts"

if exist "%GITDIR%\git.exe" set "PATH=%GITDIR%;%PATH%"
if exist "%PYDIR%\python.exe" set "PATH=%PYDIR%;%PATH%"
set "PYTHONNOUSERSITE=True"

call "%IDF_PATH%\export.bat" >nul 2>&1
if errorlevel 1 goto :no_env

cd /d "%~dp0"
idf.py %*
exit /b %ERRORLEVEL%

:no_idf
echo [x] ESP-IDF not found: IDF_PATH="%IDF_PATH%"
echo     Set IDF_PATH / IDF_TOOLS_PATH, or install via the Espressif installer.
exit /b 2

:no_env
echo [x] export.bat failed (incomplete IDF-Python environment).
echo     IDF_PATH=%IDF_PATH%
exit /b 3
