@echo off
REM =========================================================
REM  PawLife - Set up and download the local pet-care LLM
REM  (google/flan-t5-small, ~300 MB, runs fully on CPU)
REM =========================================================
REM  Run this from the pawlife\ folder:
REM    cd "C:\Users\...\pawlife"
REM    training\setup_llm.bat
REM
REM  After it finishes, optionally fine-tune:
REM    C:\plvenv\Scripts\python training\finetune_local_llm.py
REM  Then restart app.py.
REM =========================================================

echo.
echo ============================================
echo  PawLife Local LLM Setup
echo ============================================
echo.

REM ------------------------------------------------------------------
REM  Windows Store Python has a very long path that breaks PyTorch's
REM  deep include/ tree (> 260-char limit).  We use a short-path venv
REM  at  C:\plvenv  instead, which keeps all paths under 150 chars.
REM ------------------------------------------------------------------
set SHORT_VENV=C:\plvenv
set PYTHON=%SHORT_VENV%\Scripts\python.exe
set PIP=%SHORT_VENV%\Scripts\pip.exe

if not exist "%PYTHON%" (
    echo [0/5] Creating short-path virtual environment at C:\plvenv ...
    python -m venv %SHORT_VENV%
    if %ERRORLEVEL% NEQ 0 (
        echo ERROR: Could not create venv. Make sure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo       Venv created.
)

echo.
echo [1/5] Upgrading pip in short-path venv...
%PYTHON% -m pip install --upgrade pip -q
echo       Done.

echo.
echo [2/5] Installing CPU-only PyTorch (~250 MB download)...
%PIP% install torch --index-url https://download.pytorch.org/whl/cpu -q
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install PyTorch.
    pause
    exit /b 1
)
echo       PyTorch installed.

echo.
echo [3/5] Installing Transformers, SentencePiece, Accelerate...
%PIP% install transformers sentencepiece accelerate -q
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install transformers.
    pause
    exit /b 1
)
echo       Transformers + SentencePiece installed.

echo.
echo [4/5] Downloading google/flan-t5-small (~300 MB, one-time download)...
%PYTHON% -c "from pathlib import Path; import os; sys_root=Path('%~dp0').parent.resolve(); out=sys_root/'models'/'pet_llm'; out.mkdir(parents=True,exist_ok=True); print('Saving to',out)"
%PYTHON% -c "
from pathlib import Path
from transformers import T5ForConditionalGeneration, T5Tokenizer

root = Path(r'%~dp0').parent.resolve()
out  = root / 'models' / 'pet_llm'
out.mkdir(parents=True, exist_ok=True)
out_s = str(out)

print('Downloading tokenizer...')
tok = T5Tokenizer.from_pretrained('google/flan-t5-small')
tok.save_pretrained(out_s)

print('Downloading model weights...')
model = T5ForConditionalGeneration.from_pretrained('google/flan-t5-small')
model.save_pretrained(out_s)
print('Done. Saved to:', out_s)
"
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to download the model. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo [5/5] Generating training dataset...
%PYTHON% "%~dp0generate_pet_qa.py"
if %ERRORLEVEL% NEQ 0 (
    echo WARNING: Dataset generation had an issue - base model is still usable.
)

echo.
echo ============================================
echo  Setup complete!
echo ============================================
echo.
echo  Base model saved to: models\pet_llm\
echo.
echo  The PawLife app will automatically load the LLM on the next
echo  request to the AI assistant (no restart needed).
echo.
echo  Optional: Fine-tune for even better answers (60-90 min):
echo    C:\plvenv\Scripts\python training\finetune_local_llm.py
echo  Fine-tuned model saved to: models\pet_llm_finetuned\
echo.
pause
