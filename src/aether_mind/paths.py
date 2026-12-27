"""Cross-platform path resolver supporting dev trees, PyInstaller frozen bundles & AETHER_HOME."""

from __future__ import annotations
import os
import sys
from pathlib import Path


def bundle_root() -> Path:
    """Directorio raiz de recursos de solo lectura (assets, datasets)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def user_data_dir() -> Path:
    """Directorio escribible de datos de usuario (independiente del CWD del acceso directo)."""
    override = os.environ.get("AETHER_HOME", "").strip()
    if override:
        base = Path(override).expanduser().resolve()
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        base = Path(local) / "AETHER-MIND"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "AETHER-MIND"
    else:
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        base = Path(xdg) / "aether-mind"
    base.mkdir(parents=True, exist_ok=True)
    return base


def asset_path(name: str) -> Path:
    return bundle_root() / "assets" / name


def dataset_path(name: str) -> Path:
    bundled = bundle_root() / "datasets" / name
    return bundled if bundled.exists() else (user_data_dir() / "datasets" / name)


def projects_dir() -> Path:
    p = user_data_dir() / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def export_dir() -> Path:
    p = user_data_dir() / "export"
    p.mkdir(parents=True, exist_ok=True)
    return p


def inbox_dir() -> Path:
    p = user_data_dir() / "inbox_docs"
    p.mkdir(parents=True, exist_ok=True)
    return p
