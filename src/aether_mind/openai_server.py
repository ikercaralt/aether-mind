"""Zero-dependency OpenAI-compatible HTTP server (/v1/models, /v1/chat/completions + SSE streaming)."""

from __future__ import annotations
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .hybrid_rag import HybridBM25RAG
from .qwen_core import QwenCore


def create_openai_server(qwen: QwenCore, rag: Optional[HybridBM25RAG] = None, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": qwen.config.model, "object": "model", "owned_by": "aether-mind"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"}); return
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            msgs = req.get("messages", [])
            user_text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
            sys_p = qwen.system_prompt
            if rag and rag.chunks and user_text:
                hits = rag.search(user_text, top_k=2)
                if hits:
                    sys_p += "\nContexto RAG:\n" + "\n---\n".join(f"[{c.doc_id}]\n{c.text}" for c, _ in hits)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            ts = int(time.time())
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                def emit(tok: str) -> None:
                    pkt = {"id": cid, "object": "chat.completion.chunk", "created": ts, "model": qwen.config.model,
                           "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                qwen.chat_stream(user_text, system_prompt=sys_p, use_history=False, on_token=emit)
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            else:
                reply = qwen.chat(user_text, system_prompt=sys_p, use_history=False)
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": ts, "model": qwen.config.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                })

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), Handler)
