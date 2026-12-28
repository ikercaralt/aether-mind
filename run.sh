#!/usr/bin/env bash
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=".venv"
[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
if [ ! -f "$VENV/.installed" ] || [ "requirements.txt" -nt "$VENV/.installed" ]; then
    python3 -m pip install --upgrade pip --quiet
    python3 -m pip install -r requirements.txt --quiet
    touch "$VENV/.installed"
fi

# VTK/PyVistaQt es mucho mas estable bajo X11/XWayland que Wayland nativo
if [ "$(uname -s)" = "Linux" ] && [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
    export QT_QPA_PLATFORM=xcb
fi

# Soporte opcional --software-gl o --no-3d
ARGS=()
for a in "$@"; do
    case "$a" in
        --software-gl) export LIBGL_ALWAYS_SOFTWARE=1 ;;
        --no-3d) export AETHER_NO_3D=1 ;;
        *) ARGS+=("$a") ;;
    esac
done

exec python3 main.py "${ARGS[@]}"
