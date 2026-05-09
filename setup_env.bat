@echo off
setlocal

if not exist ".venv" (
	echo [INFO] Creating virtual environment in .venv ...
	py -3 -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

if exist "requirements.txt" (
	echo [INFO] Installing dependencies from requirements.txt ...
	pip install -r requirements.txt
)

echo.
echo [DONE] Environment ready.
echo        Activate later with: .venv\Scripts\activate.bat

endlocal
@echo off
echo =============================================
echo  PPE Detection System - Environment Setup
echo =============================================

:: Create virtual environment
echo [1/4] Creating virtual environment...
python -m venv ppe_env

:: Activate it
echo [2/4] Activating environment...
call ppe_env\Scripts\activate.bat

:: Upgrade pip
echo [3/4] Upgrading pip...
python -m pip install --upgrade pip

:: Install requirements
echo [4/4] Installing dependencies...
pip install -r requirements.txt

:: Create folder structure
echo [5/5] Creating folders...
if not exist data\raw mkdir data\raw
if not exist data\sample_videos mkdir data\sample_videos
if not exist models\weights mkdir models\weights
if not exist outputs mkdir outputs
if not exist logs mkdir logs

echo.
echo =============================================
echo  Setup complete!
echo  To activate env later: call ppe_env\Scripts\activate.bat
echo  Then run: python data\download_dataset.py
echo =============================================
pause