@echo off
cd /d "%~dp0.."
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe exhibition\exhibit_app.py %*
) else (
    where python >nul 2>&1 && (
        python exhibition\exhibit_app.py %*
    ) || (
        py -3.10 exhibition\exhibit_app.py %*
    )
)
if errorlevel 1 pause
