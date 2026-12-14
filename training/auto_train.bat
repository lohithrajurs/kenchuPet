@echo off
REM PawLife — one-command training pipeline (Windows)
REM ===================================================
REM Downloads free datasets, trains MobileNetV2, exports to ONNX,
REM and deploys the model so the app uses it immediately on restart.
REM
REM Requirements: Python 3.9+ on PATH, ~4 GB free disk space, ~30 min training time.
REM
REM Optional (for condition-class images):
REM   set KAGGLE_USERNAME=your_username
REM   set KAGGLE_KEY=your_api_key
REM

setlocal enabledelayedexpansion

echo.
echo =========================================================
echo  PawLife model training pipeline
echo =========================================================
echo.

REM --- locate script directory (repo root is one level up) ---
set SCRIPT_DIR=%~dp0
set ROOT=%SCRIPT_DIR%..
set TRAIN_VENV=%SCRIPT_DIR%train_venv

REM --- Step 1: create training virtual environment ---
echo [1/7] Creating training virtual environment...
if not exist "%TRAIN_VENV%\Scripts\activate.bat" (
    python -m venv "%TRAIN_VENV%"
    if errorlevel 1 ( echo ERROR: could not create venv. Is Python 3.9+ installed? & exit /b 1 )
)
call "%TRAIN_VENV%\Scripts\activate.bat"

REM --- Step 2: install dependencies ---
echo [2/7] Installing TensorFlow, scikit-learn, tf2onnx, onnxruntime...
pip install --quiet tensorflow scikit-learn tf2onnx onnxruntime onnx pillow
if errorlevel 1 ( echo ERROR: pip install failed. & exit /b 1 )

REM --- Step 3: download datasets ---
echo [3/7] Downloading datasets...
python "%SCRIPT_DIR%download_dataset.py"
if errorlevel 1 ( echo ERROR: dataset download failed. & exit /b 1 )

REM --- Step 4: build manifest ---
echo [4/7] Building manifest CSV...
python "%SCRIPT_DIR%build_manifest.py" "%SCRIPT_DIR%data\raw_images" --out "%SCRIPT_DIR%data\manifest.csv"
if errorlevel 1 ( echo ERROR: build_manifest failed. & exit /b 1 )

REM --- Step 5: split dataset ---
echo [5/7] Splitting into train / val / test...
python "%SCRIPT_DIR%prepare_dataset.py" "%SCRIPT_DIR%data\manifest.csv" --min-per-class 100
if errorlevel 1 ( echo ERROR: prepare_dataset failed. & exit /b 1 )

REM --- Step 6: train ---
echo [6/7] Training MobileNetV2 (this may take 20-60 minutes on CPU)...
python "%SCRIPT_DIR%train.py" "%SCRIPT_DIR%data\split.csv" --epochs 20
if errorlevel 1 ( echo ERROR: training failed. & exit /b 1 )

REM --- Step 7: export to ONNX and deploy ---
echo [7/7] Exporting to ONNX and deploying...
python "%SCRIPT_DIR%export_onnx.py" ^
    --model "%ROOT%\inference_service\model\model.keras" ^
    --meta  "%ROOT%\inference_service\model\metadata.json" ^
    --out   "%ROOT%\models"
if errorlevel 1 ( echo ERROR: export failed. & exit /b 1 )

echo.
echo =========================================================
echo  Done! Restart app.py to load the trained model.
echo  The amber warning banner will disappear once a trained
echo  model is detected.
echo =========================================================
echo.
pause
