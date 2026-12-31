@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe scripts\run_enrollment_panel.py %*
) else (
    where python >nul 2>&1 && (
        python scripts\run_enrollment_panel.py %*
    ) || (
        py -3.10 scripts\run_enrollment_panel.py %*
    )
)
if errorlevel 1 pause
