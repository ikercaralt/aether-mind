"""Safe stdlib Markdown-to-HTML renderer for dark QTextBrowser chat cards."""

from __future__ import annotations
import html
import re

_BT = "`" * 3
_FENCE_RE = re.compile(_BT + r"([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)" + _BT, re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*([^\*\n]+)\*\*")


def md_to_html(text: str) -> str:
    """Convierte bloques de codigo cercados, codigo inline y negritas a HTML seguro."""
    blocks: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        lang = (match.group(1) or "text").upper()
        code = html.escape(match.group(2).rstrip())
        card = (
            "<div style='margin:6px 0; background:#090d12; border:1px solid #30363d; border-radius:6px;'>"
            f"<div style='background:#161b22; color:#58a6ff; font-size:10px; font-weight:700; padding:3px 8px; border-bottom:1px solid #30363d;'>{lang}</div>"
            f"<pre style='margin:0; padding:8px; color:#e6edf3; font-family:Consolas,monospace; font-size:11px; white-space:pre-wrap;'>{code}</pre>"
            "</div>"
        )
        idx = len(blocks)
        blocks.append(card)
        return f"\x00CODEBLOCK_{idx}\x00"

    work = _FENCE_RE.sub(_stash_code, text)
    work = html.escape(work)
    work = _BOLD_RE.sub(r"<b style='color:#f0f6fc;'>\1</b>", work)
    work = _INLINE_CODE_RE.sub(
        r"<code style='background:#1f242c; color:#79c0ff; padding:1px 4px; border-radius:3px; font-family:Consolas,monospace;'>\1</code>",
        work,
    )
    work = work.replace("\n", "<br>")
    for idx, card in enumerate(blocks):
        work = work.replace(f"\x00CODEBLOCK_{idx}\x00", card)
    return work


def format_chat_message(role: str, content: str) -> str:
    palette = {
        "user": ("#58a6ff", "#132030", "Tu"),
        "assistant": ("#3fb950", "#101b16", "Aether · Qwen2.5-Coder"),
        "tool": ("#d29922", "#1c1810", "Herramienta"),
        "error": ("#f85149", "#241315", "Error"),
    }
    fg, bg, label = palette.get(role, ("#8b949e", "#161b22", role))
    body = md_to_html(content)
    return (
        f"<div style='margin:8px 0; padding:8px 10px; background:{bg}; border-left:3px solid {fg}; border-radius:4px;'>"
        f"<div style='color:{fg}; font-size:10px; font-weight:700; margin-bottom:4px;'>{label}</div>"
        f"<div style='color:#e6edf3; line-height:1.45;'>{body}</div>"
        "</div>"
    )
