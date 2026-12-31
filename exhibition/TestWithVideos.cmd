@echo off
cd /d "%~dp0.."
REM Usage: TestWithVideos.cmd [--retrain] path\to\train.mp4 path\to\play.mp4
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe exhibition\test_with_videos.py %*
) else (
    where python >nul 2>&1 && (
        python exhibition\test_with_videos.py %*
    ) || (
        py -3.10 exhibition\test_with_videos.py %*
    )
)
if errorlevel 1 pause
