@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Python was not found. Install Python 3.11+ and add it to PATH.
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

"%PYTHON%" -c "import pandas, numpy, scipy, statsmodels, matplotlib, seaborn, yaml" >nul 2>nul
if errorlevel 1 (
    echo ERROR: Project dependencies are missing.
    echo Install them first with: %PYTHON% -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo [1/3] Running the reproducible local benchmark...
"%PYTHON%" src\benchmark.py
if errorlevel 1 goto failed

echo [2/3] Processing human data and statistical analyses...
"%PYTHON%" src\process_data.py
if errorlevel 1 goto failed

echo [3/3] Generating figures...
"%PYTHON%" src\visualize.py
if errorlevel 1 goto failed

echo.
echo Complete. See data\processed\ and reports\figures\.
pause
exit /b 0

:failed
echo.
echo ERROR: A pipeline step failed. Read the error above; later steps were not run.
pause
exit /b 1
