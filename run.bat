@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ================================================================================
echo  AETHER-MIND AI ENGINE -- By Iker Caralt Amaro
echo  Entorno de Ejecucion Neuronal e Inferencia Cientifica
echo ================================================================================

where python >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python no fue detectado en PATH. Instale Python 3.10+.
    pause
    exit /b 1
)

set VENV_DIR=.venv
if not exist "%VENV_DIR%" (
    echo [INFO] Creando entorno virtual en %VENV_DIR%...
    python -m venv %VENV_DIR%
)

call "%VENV_DIR%\Scripts\activate.bat"

if not exist "%VENV_DIR%\.installed" (
    echo [INFO] Instalando librerias...
    python -m pip install --upgrade pip --quiet
    pip install -r requirements.txt --quiet
    echo 1 > "%VENV_DIR%\.installed"
)

python main.py %*
