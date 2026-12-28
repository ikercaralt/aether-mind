"""Single Source of Truth LLM Core: Qwen2.5-Coder via Ollama with history, NDJSON streaming & cancel."""

from __future__ import annotations
import json
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_MODEL = os.environ.get("AETHER_QWEN_MODEL", "qwen2.5-coder:7b")
DEFAULT_URL = os.environ.get("AETHER_OLLAMA_URL", "http://127.0.0.1:11434")

SYSTEM_ENGINEER = (
    "Eres AETHER-MIND (By Iker Caralt Amaro), asistente tecnico de ingenieria industrial, "
    "informatica, automatica, robotica 6-DOF y CAD 3D (SI: m, kg, s, N, Pa) basado en Qwen2.5-Coder. "
    "Se claro, riguroso, usa bloques de codigo completos sin placeholders y cita fuentes cuando haya contexto RAG."
)


@dataclass
class QwenConfig:
    base_url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.2
    max_tokens: int = 1280
    max_history_turns: int = 18
    timeout_sec: float = 120.0


class QwenCore:
    def __init__(self, config: Optional[QwenConfig] = None, system_prompt: str = SYSTEM_ENGINEER) -> None:
        self.config = config or QwenConfig()
        self.system_prompt = system_prompt
        self.history: List[Dict[str, str]] = []

    def _request_json(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = self.config.base_url.rstrip("/") + path
        if payload is not None:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health_check(self) -> Tuple[bool, List[str], str]:
        try:
            data = self._request_json("/api/tags")
            models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
            ok = any(m == self.config.model or m.startswith(self.config.model + ":") for m in models)
            if ok:
                return True, models, f"Qwen activo: {self.config.model}"
            return False, models, f"Falta '{self.config.model}'. Ejecuta: ollama pull {self.config.model}"
        except urllib.error.URLError as exc:
            return False, [], f"Ollama no accesible en {self.config.base_url} ({exc.reason})."

    def clear_history(self) -> None:
        self.history.clear()

    def save_history(self, filepath: str) -> None:
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.history, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_history(self, filepath: str) -> None:
        p = Path(filepath)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.history = [m for m in data if isinstance(m, dict) and "role" in m and "content" in m]

    def _build_messages(self, prompt: str, system_prompt: Optional[str], use_history: bool) -> List[Dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt if system_prompt is None else system_prompt}]
        if use_history and self.history:
            msgs.extend(self.history[-(self.config.max_history_turns * 2):])
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def _append_turn(self, user_text: str, assistant_text: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        limit = self.config.max_history_turns * 2
        if len(self.history) > limit:
            self.history = self.history[-limit:]

    def chat(
        self, prompt: str, system_prompt: Optional[str] = None, temperature: Optional[float] = None,
        json_mode: bool = False, max_tokens: Optional[int] = None, use_history: bool = False,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.config.model, "stream": False,
            "messages": self._build_messages(prompt, system_prompt, use_history),
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature,
                "num_predict": self.config.max_tokens if max_tokens is None else max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        data = self._request_json("/api/chat", payload)
        content = str(data.get("message", {}).get("content", "")).strip()
        if not content:
            raise RuntimeError(f"Respuesta vacia de Qwen ({self.config.model}).")
        if use_history:
            self._append_turn(prompt, content)
        return content

    def chat_stream(
        self, prompt: str, system_prompt: Optional[str] = None, temperature: Optional[float] = None,
        use_history: bool = True, on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        url = self.config.base_url.rstrip("/") + "/api/chat"
        payload = {
            "model": self.config.model, "stream": True,
            "messages": self._build_messages(prompt, system_prompt, use_history),
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature,
                "num_predict": self.config.max_tokens,
            },
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        chunks: List[str] = []
        with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
            for raw_line in resp:
                if cancel_event is not None and cancel_event.is_set():
                    chunks.append("\n[Generacion cancelada por el usuario]")
                    break
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                obj = json.loads(line)
                tok = str(obj.get("message", {}).get("content", ""))
                if tok:
                    chunks.append(tok)
                    if on_token is not None:
                        on_token(tok)
                if obj.get("done"):
                    break
        full = "".join(chunks).strip()
        if use_history and full:
            self._append_turn(prompt, full)
        return full

    def answer_with_rag(self, query: str, contexts: List[Tuple[Any, float]]) -> str:
        if contexts:
            ctx = "\n---\n".join(f"[{c.doc_id} | rrf={s:.4f}]\n{c.text}" for c, s in contexts)
            sys_p = self.system_prompt + "\nContexto documental verificado (cita [doc_id]):\n" + ctx
        else:
            sys_p = self.system_prompt
        return self.chat(query, system_prompt=sys_p, temperature=0.1, use_history=False)
