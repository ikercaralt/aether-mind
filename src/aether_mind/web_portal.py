"""Zero-dependency dark responsive Web/LAN Portal with optional Bearer token auth & XSS-safe JS."""

from __future__ import annotations
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .agent_tools import AetherAgent
from .hardware_doctor import run_hardware_doctor
from .project_memory import ProjectMemory
from .qwen_core import QwenCore

_PORTAL_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AETHER-MIND Portal</title>
<style>
  :root{color-scheme:dark;--bg:#0d0f12;--card:#161b22;--bd:#30363d;--fg:#e6edf3;--ac:#58a6ff;--ok:#3fb950;}
  *{box-sizing:border-box;font-family:-apple-system,Segoe UI,Roboto,sans-serif}
  body{margin:0;background:var(--bg);color:var(--fg);display:flex;flex-direction:column;height:100vh}
  header{background:var(--card);border-bottom:1px solid var(--bd);padding:10px 14px;display:flex;justify-content:space-between;align-items:center}
  header b{color:var(--ac);letter-spacing:.5px}
  #log{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px}
  .msg{max-width:88%;padding:9px 12px;border-radius:8px;white-space:pre-wrap;line-height:1.4;border:1px solid var(--bd);font-size:14px}
  .user{align-self:flex-end;background:#132030;border-color:#1f6feb}
  .bot{align-self:flex-start;background:var(--card);border-left:3px solid var(--ok)}
  .tool{align-self:flex-start;background:#1c1810;border-left:3px solid #d29922;font-family:monospace;font-size:12px}
  form{display:flex;gap:8px;padding:10px;background:var(--card);border-top:1px solid var(--bd);flex-wrap:wrap}
  input[type=text],input[type=password]{flex:1;min-width:160px;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:10px}
  button{background:#1f6feb;color:#fff;border:0;border-radius:6px;padding:10px 16px;font-weight:600;cursor:pointer}
  label{display:flex;align-items:center;gap:4px;font-size:12px;color:#8b949e}
</style>
</head>
<body>
<header><div><b>AETHER-MIND</b> <small>· Qwen2.5-Coder</small></div><small id="st">conectando...</small></header>
<div id="log"></div>
<form id="f">
  <input id="tok" type="password" placeholder="Token (si aplica)" style="max-width:150px">
  <label><input id="ag" type="checkbox" checked>Tools</label>
  <input id="q" type="text" placeholder="Pregunta, codigo, PID, REBT, CAD..." required>
  <button type="submit">Enviar</button>
</form>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),ag=document.getElementById('ag'),tok=document.getElementById('tok'),st=document.getElementById('st');
function add(cls,txt){const d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;log.appendChild(d);log.scrollTop=log.scrollHeight;}
async function hdr(){const h={'Content-Type':'application/json'};if(tok.value)h['Authorization']='Bearer '+tok.value;return h;}
fetch('/api/status').then(r=>r.json()).then(d=>{st.textContent=d.model+' · '+d.vendor+' · RAG:'+d.chunks;}).catch(()=>{st.textContent='offline';});
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();const txt=q.value.trim();if(!txt)return;q.value='';add('user',txt);
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:await hdr(),body:JSON.stringify({message:txt,use_tools:ag.checked})});
    const d=await r.json();
    if(!r.ok){add('tool','Error '+r.status+': '+(d.error||'unauthorized'));return;}
    (d.events||[]).forEach(ev=>add('tool','['+ev.tool+'] '+JSON.stringify(ev.result).slice(0,220)));
    add('bot',d.reply||'');
  }catch(err){add('tool','Red: '+err);}
});
</script>
</body>
</html>
"""


def create_web_portal(
    qwen: QwenCore,
    memory: ProjectMemory,
    agent: AetherAgent,
    host: str = "127.0.0.1",
    port: int = 8090,
    api_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    token = api_token if api_token is not None else os.environ.get("AETHER_API_TOKEN", "")
    hw = run_hardware_doctor()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not token:
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {token}"

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                body = _PORTAL_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._json(200, {"model": qwen.config.model, "vendor": hw.vendor, "project": memory.name, "chunks": len(memory.rag.chunks), "auth_required": bool(token)})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/chat":
                self._json(404, {"error": "not found"}); return
            if not self._authorized():
                self._json(401, {"error": "Bearer token invalido o ausente"}); return
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            msg = str(req.get("message", "")).strip()
            use_tools = bool(req.get("use_tools", True))
            if not msg:
                self._json(400, {"error": "message vacio"}); return
            try:
                if use_tools:
                    rep = agent.reply(msg)
                    qwen.save_history(str(memory.hist_path))
                    evs = [{"tool": e.payload["tool"], "result": e.payload["result"]} for e in rep.events if e.kind == "tool_result"]
                    self._json(200, {"reply": rep.message, "events": evs})
                else:
                    hits = memory.rag.search(msg, top_k=3) if memory.rag.chunks else []
                    reply = qwen.answer_with_rag(msg, hits)
                    qwen._append_turn(msg, reply)
                    qwen.save_history(str(memory.hist_path))
                    self._json(200, {"reply": reply, "events": []})
            except Exception as exc:
                self._json(500, {"error": str(exc)})

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), Handler)
