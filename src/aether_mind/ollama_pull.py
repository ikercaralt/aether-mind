"""Streaming Ollama /api/pull client with live percentage progress for Desktop GUI onboarding."""

from __future__ import annotations
import json
import urllib.request
from typing import Callable, Optional


def pull_model_stream(
    model_name: str,
    base_url: str = "http://127.0.0.1:11434",
    on_progress: Optional[Callable[[str, int], None]] = None,
    timeout_sec: float = 1800.0,
) -> bool:
    url = base_url.rstrip("/") + "/api/pull"
    payload = json.dumps({"name": model_name, "stream": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")

    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            status = str(obj.get("status", "descargando"))
            total = int(obj.get("total", 0) or 0)
            completed = int(obj.get("completed", 0) or 0)
            pct = int((completed / total) * 100) if total > 0 else (100 if status == "success" else 0)
            if on_progress is not None:
                on_progress(status, max(0, min(100, pct)))
            if status == "success":
                return True
    return True
