@echo off
cd /d "%~dp0"

if not exist app.py (
  echo app.py is not in this folder.
  echo Please unzip the whole file first, then open run.bat inside the brick_app folder.
  pause
  exit /b 1
)

python --version >nul 2>&1
if errorlevel 1 (
  echo Python not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

python -c "import streamlit, ultralytics, cv2" >nul 2>&1
if errorlevel 1 (
  echo Installing packages for the recognition model. The first time takes a few minutes...
  python -m pip install -r requirements-model.txt
)

python -m streamlit run app.py
pause
