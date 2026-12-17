@echo off
REM Installs the CUDA (GPU) build of PyTorch for the RTX 5070, then restarts training.
REM 1) stops a training run that is using the CPU, 2) swaps CPU PyTorch for the CUDA 12.8 build,
REM 3) checks the GPU works, 4) starts train_more_data.py again (downloads are reused).
setlocal
cd /d "%~dp0"
title TRAFFIQ GPU setup
set "PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
set "LOG=%~dp0gpu_setup_log.txt"
echo ===== GPU setup %DATE% %TIME% =====>> "%LOG%"

echo Stopping the CPU training run...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*train_more_data.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; 'stopped ' + $_.ProcessId }" >> "%LOG%" 2>&1
timeout /t 5 /nobreak >nul

echo Repairing pip (its temp_dir.py file was deleted)...
set "PYTHONPATH=%~dp0tools\pip-26.3.1-py3-none-any.whl"
"%PY%" -m pip install --force-reinstall --no-deps pip >> "%LOG%" 2>&1
set "PYTHONPATH="
"%PY%" -m pip --version >> "%LOG%" 2>&1
if errorlevel 1 (
  echo pip repair failed - see gpu_setup_log.txt
  echo pip repair failed.>> "%LOG%"
  pause
  exit /b 1
)

echo Checking installed packages for missing files...
"%PY%" "%~dp0tools\check_packages.py" >> "%LOG%" 2>&1
for %%A in ("%~dp0tools\broken_packages.txt") do if %%~zA gtr 0 (
  echo Reinstalling damaged packages...>> "%LOG%"
  "%PY%" -m pip install --force-reinstall --no-deps -r "%~dp0tools\broken_packages.txt" >> "%LOG%" 2>&1
  "%PY%" "%~dp0tools\check_packages.py" >> "%LOG%" 2>&1
)

echo Installing PyTorch with CUDA (about 3 GB)...
"%PY%" -m pip uninstall -y torch torchvision >> "%LOG%" 2>&1
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> "%LOG%" 2>&1
"%PY%" -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo CUDA build not working, trying CUDA 13.0 build...>> "%LOG%"
  "%PY%" -m pip uninstall -y torch torchvision >> "%LOG%" 2>&1
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 >> "%LOG%" 2>&1
  "%PY%" -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" >> "%LOG%" 2>&1
)
if errorlevel 1 (
  echo GPU setup failed. Restoring the CPU build so nothing is left broken.>> "%LOG%"
  "%PY%" -m pip install torch torchvision >> "%LOG%" 2>&1
  echo GPU setup failed - see gpu_setup_log.txt
  pause
  exit /b 1
)
echo GPU ready.>> "%LOG%"

echo Starting training on the GPU...
"%PY%" -u train_more_data.py
echo.
pause
