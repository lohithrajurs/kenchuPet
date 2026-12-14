@echo off
REM PawLife — one-command training pipeline (Windows)
REM ===================================================
REM Downloads free datasets, generates synthetic condition images,
REM trains MobileNetV2, exports to ONNX, and deploys the model.
REM
REM Requirements: Python 3.9+ on PATH, ~4 GB free disk space.
REM Training time: ~20-60 min on CPU.
REM
REM Optional (for real condition-class images from Kaggle):
REM   set KAGGLE_USERNAME=your_username
REM   set KAGGLE_KEY=your_api_key
REM

setlocal enabledelayedexpansion

echo.
echo =========================================================
echo  PawLife model training pipeline
echo =========================================================
echo.

REM --- locate directories (absolute paths to avoid nesting bugs) ---
set SCRIPT_DIR=%~dp0
REM Remove trailing backslash from SCRIPT_DIR
if "%SCRIPT_DIR:~-1%"=="\" set SCRIPT_DIR=%SCRIPT_DIR:~0,-1%
set ROOT=%SCRIPT_DIR%\..
set TRAIN_VENV=%SCRIPT_DIR%\train_venv
set DATA_DIR=%SCRIPT_DIR%\data
set RAW_DIR=%DATA_DIR%\raw_images
set MANIFEST=%DATA_DIR%\manifest.csv
set SPLIT=%DATA_DIR%\split.csv
set MODEL_OUT=%ROOT%\inference_service\model

REM --- Step 1: create training virtual environment ---
echo [1/8] Creating training virtual environment...
if not exist "%TRAIN_VENV%\Scripts\activate.bat" (
    python -m venv "%TRAIN_VENV%"
    if errorlevel 1 ( echo ERROR: could not create venv. Is Python 3.9+ on PATH? & exit /b 1 )
)
call "%TRAIN_VENV%\Scripts\activate.bat"

REM --- Step 2: install dependencies ---
echo [2/8] Installing TensorFlow, scikit-learn, tf2onnx, onnxruntime, pillow...
pip install --quiet tensorflow scikit-learn tf2onnx onnxruntime onnx pillow numpy
if errorlevel 1 ( echo ERROR: pip install failed. & exit /b 1 )

REM --- Step 3: download Oxford-IIIT Pet Dataset (normal_appearance) ---
echo [3/8] Downloading datasets...
python "%SCRIPT_DIR%\download_dataset.py"
if errorlevel 1 ( echo ERROR: dataset download failed. & exit /b 1 )

REM --- Step 4: generate synthetic condition images ---
echo [4/8] Generating synthetic condition-class images...
python "%SCRIPT_DIR%\generate_synthetic_conditions.py" ^
    --src "%RAW_DIR%\normal_appearance" ^
    --dst "%RAW_DIR%" ^
    --per-class 1000
if errorlevel 1 ( echo ERROR: synthetic image generation failed. & exit /b 1 )

REM --- Step 5: build manifest ---
echo [5/8] Building manifest CSV...
python "%SCRIPT_DIR%\build_manifest.py" "%RAW_DIR%" --out "%MANIFEST%"
if errorlevel 1 ( echo ERROR: build_manifest failed. & exit /b 1 )

REM --- Step 6: split dataset ---
echo [6/8] Splitting into train / val / test...
python "%SCRIPT_DIR%\prepare_dataset.py" "%MANIFEST%" --min-per-class 100 --out "%SPLIT%"
if errorlevel 1 ( echo ERROR: prepare_dataset failed. & exit /b 1 )

REM --- Step 7: train ---
echo [7/8] Training MobileNetV2 (this may take 20-60 minutes on CPU)...
python "%SCRIPT_DIR%\train.py" "%SPLIT%" --epochs 20 --finetune-epochs 5 --out "%MODEL_OUT%"
if errorlevel 1 ( echo ERROR: training failed. & exit /b 1 )

REM --- Step 8: export to ONNX and deploy ---
echo [8/8] Exporting to ONNX and deploying to models/ ...
python "%SCRIPT_DIR%\export_onnx.py" ^
    --model "%MODEL_OUT%\model.keras" ^
    --meta  "%MODEL_OUT%\metadata.json" ^
    --out   "%ROOT%\models"
if errorlevel 1 ( echo ERROR: ONNX export failed. & exit /b 1 )

echo.
echo =========================================================
echo  Done! Restart app.py to load the trained model.
echo  The amber warning banner will disappear automatically.
echo  Run: python -m pytest tests/test_ai.py -q  to verify.
echo =========================================================
echo.
pause
