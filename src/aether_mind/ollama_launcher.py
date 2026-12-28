"""Start the local Ollama service on demand and report startup failures."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .paths import user_data_dir
from .qwen_core import DEFAULT_URL


def _is_ready(base_url: str, timeout_sec: float = 0.5) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_sec):
            return True
    except (OSError, urllib.error.URLError):
        return False


def ensure_ollama_running(base_url: str = DEFAULT_URL, startup_timeout_sec: float = 15.0) -> None:
    """Return when Ollama responds; otherwise start `ollama serve` or raise clearly."""
    if _is_ready(base_url):
        return

    executable = shutil.which("ollama")
    if executable is None:
        raise RuntimeError(
            "Ollama no está instalado o no está en PATH. Instálalo y vuelve a iniciar AETHER-MIND."
        )

    log_path = user_data_dir() / "logs" / "ollama.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        try:
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(
                    [executable, "serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
            else:
                subprocess.Popen(
                    [executable, "serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            raise RuntimeError(f"No se pudo iniciar Ollama: {exc}") from exc

    deadline = time.monotonic() + startup_timeout_sec
    while time.monotonic() < deadline:
        if _is_ready(base_url):
            return
        time.sleep(0.25)

    try:
        detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:].strip()
    except OSError:
        detail = ""
    suffix = f"\nLog: {detail}" if detail else ""
    raise RuntimeError(
        f"Ollama no respondió en {base_url} tras {startup_timeout_sec:.0f} s.{suffix}"
    )
