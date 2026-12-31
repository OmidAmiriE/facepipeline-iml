@echo off
setlocal
REM One-time Windows setup: creates a local Python 3.10/3.11 environment (.venv),
REM installs dependencies, and downloads required analysis models.
cd /d "%~dp0"

set "PY="
py -3.10 -c "import sys" >nul 2>&1 && set "PY=py -3.10"
if not defined PY py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY (
    echo Python 3.10 or 3.11 was not found.
    echo Install Python 3.10 or 3.11 from https://www.python.org/downloads/
    echo ^(tick "Add python.exe to PATH"^) and run SetupNewPC.cmd again.
    pause
    exit /b 1
)

if not exist .venv\Scripts\python.exe (
    echo Creating local virtual environment in .venv ...
    %PY% -m venv .venv || goto :fail
)

echo Upgrading pip...
.venv\Scripts\python.exe -m pip install --upgrade pip || goto :fail

echo Installing PyTorch ^(CPU build^)...
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu || goto :fail

echo Installing project requirements...
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail

echo Downloading pretrained analysis models...
.venv\Scripts\python.exe scripts\download_models.py

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo.
    echo Note: ffmpeg was not found on PATH. Install it ^(e.g. "winget install Gyan.FFmpeg"^)
    echo for Whisper transcription, audio extraction, and video timing sync.
)

echo.
echo Setup complete. Run OpenPanel.cmd or exhibition\OpenExhibition.cmd to start.
pause
exit /b 0

:fail
echo.
echo Setup failed. Review the error messages above.
pause
exit /b 1
