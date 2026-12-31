@echo off
cd /d "%~dp0.."
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe exhibition\find_camera.py %*
) else (
    where python >nul 2>&1 && (
        python exhibition\find_camera.py %*
    ) || (
        py -3.10 exhibition\find_camera.py %*
    )
)
pause
