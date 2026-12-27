@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv" python -m venv .venv
call ".venv\Scripts\activate.bat"
if not exist ".venv\.installed" (
    python -m pip install --upgrade pip --quiet
    pip install -r requirements.txt --quiet
    echo 1 > ".venv\.installed"
)
python main.py %*
