@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" neuro_ui.py
) else (
    python neuro_ui.py
)
if errorlevel 1 pause
