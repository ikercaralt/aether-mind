"""Background polling watcher: auto-ingests new/modified docs in inbox_docs/ into ProjectMemory."""

from __future__ import annotations
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from .project_memory import ProjectMemory

_SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".py", ".c", ".h", ".cpp", ".hpp", ".rs", ".tex"}
_LOGGER = logging.getLogger(__name__)


class WorkspaceWatcher:
    def __init__(
        self,
        watch_dir: str,
        memory: ProjectMemory,
        interval_sec: float = 1.5,
        on_ingested: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.interval_sec = interval_sec
        self.on_ingested = on_ingested
        self._seen: Dict[str, Tuple[int, int]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def scan_once(self) -> int:
        ingested = 0
        for p in self.watch_dir.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in _SUPPORTED_EXTS:
                continue
            st = p.stat()
            sig = (st.st_mtime_ns, st.st_size)
            key = str(p.resolve())
            if self._seen.get(key) == sig:
                continue
            self._seen[key] = sig
            added = self.memory.ingest_file(str(p))
            ingested += added
            if self.on_ingested is not None:
                self.on_ingested(p.name, added)
        return ingested

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception:
                _LOGGER.exception("Workspace watcher scan failed for %s", self.watch_dir)
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="aether-watcher")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
