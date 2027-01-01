@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python "%~dp0check_env.py" %*
) else (
    py -3 "%~dp0check_env.py" %*
)
if errorlevel 1 pause
