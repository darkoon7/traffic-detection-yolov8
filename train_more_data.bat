@echo off
REM Double-click to download more datasets and train TRAFFIQ on your GPU.
REM Downloads about 2 GB the first time (cached in the datasets folder).
REM Progress is also written to train_log.txt.
REM Options can follow, e.g.:  train_more_data.bat --epochs 80 --batch 8 --original D:\datasets\aguanambi
setlocal
cd /d "%~dp0"
title TRAFFIQ training

REM Find a Python that has ultralytics and PyTorch installed.
set "PY="
for %%P in ("%~dp0.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%USERPROFILE%\PyCharmMiscProject\.venv\Scripts\python.exe" "C:\Python314\python.exe" "%LOCALAPPDATA%\Programs\Python\Python314\python.exe") do (
  if not defined PY if exist %%P (
    %%P -c "import ultralytics, torch" >nul 2>&1 && set "PY=%%~P"
    if not defined PY (
      echo ---- %%~P>> train_log.txt
      %%P -c "import sys; print(sys.version)" >> train_log.txt 2>&1
      %%P -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" >> train_log.txt 2>&1
      %%P -c "import ultralytics; print('ultralytics', ultralytics.__version__)" >> train_log.txt 2>&1
    )
  )
)
if not defined PY ( py -c "import ultralytics, torch" >nul 2>&1 && set "PY=py" )
if not defined PY ( python -c "import ultralytics, torch" >nul 2>&1 && set "PY=python" )
if not defined PY (
  echo Could not find a Python with ultralytics and torch installed.
  echo Install them with:  pip install -r requirements.txt
  echo Could not find a Python with ultralytics and torch installed.>> train_log.txt
  pause
  exit /b 1
)

echo Using Python: %PY%
"%PY%" -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - training would run on CPU')"
"%PY%" -u train_more_data.py %*
echo.
pause
