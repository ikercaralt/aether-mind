#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -x ".venv/bin/python" ] || { echo "[ERROR] Ejecuta ./run.sh primero para crear .venv" >&2; exit 1; }
.venv/bin/python -m pip freeze --exclude-editable | sort > requirements.lock
echo "[OK] Lockfile generado en requirements.lock ($(wc -l < requirements.lock) paquetes)."
