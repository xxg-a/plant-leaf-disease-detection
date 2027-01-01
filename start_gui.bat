@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python "%~dp0src\gui_app.py"
) else (
    py -3 "%~dp0src\gui_app.py"
)
if errorlevel 1 pause
