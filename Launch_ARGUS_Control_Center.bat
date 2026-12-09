@echo off
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

if not exist ".venv-win\Scripts\python.exe" (
    echo ARGUS Windows environment was not found.
    echo Run the setup instructions for this project first.
    pause
    exit /b 1
)

".venv-win\Scripts\python.exe" "scripts\run_argus_launcher.py"
if errorlevel 1 pause
