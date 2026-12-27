#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================================"
echo " AETHER-MIND AI ENGINE — By Iker Caralt Amaro"
echo " Entorno de Ejecución Neuronal e Inferencia Científica"
echo "================================================================================"

if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python 3.10+ es requerido pero no está en PATH."
    exit 1
fi

VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "[INFO] Inicializando entorno virtual aislado en $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

INSTALL_FLAG="$VENV_DIR/.installed"
if [ ! -f "$INSTALL_FLAG" ] || [ "requirements.txt" -nt "$INSTALL_FLAG" ]; then
    echo "[INFO] Instalando dependencias..."
    python3 -m pip install --upgrade pip --quiet
    python3 -m pip install -r requirements.txt --quiet
    touch "$INSTALL_FLAG"
fi

echo "[INFO] Arrancando núcleo AETHER-MIND..."
exec python3 main.py "$@"
