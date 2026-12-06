@echo off
cd /d "%~dp0"
if exist "E:\Python\Python312\python.exe" (
  "E:\Python\Python312\python.exe" -m no_minimap_lab.run --map-id 101000000 --backend xfeat-cuda %*
) else (
  python -m no_minimap_lab.run --map-id 101000000 --backend xfeat-cuda %*
)
if errorlevel 1 pause
