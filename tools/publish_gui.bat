@echo off
rem Double-click to open the release window (tools\publish_gui.py).
rem Dropping an installer .exe onto this file opens the window with it already chosen.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" tools\publish_gui.py %*
if errorlevel 1 pause
