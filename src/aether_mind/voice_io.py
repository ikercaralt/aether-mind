"""Offline optional voice interface (whisper-cli/whisper STT + piper/espeak-ng/say TTS)."""

from __future__ import annotations
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional


class OfflineVoiceIO:
    def __init__(self, piper_model: Optional[str] = None) -> None:
        self.stt_bin = shutil.which("whisper-cli") or shutil.which("whisper")
        self.tts_bin = shutil.which("piper") or shutil.which("espeak-ng") or shutil.which("espeak") or shutil.which("say")
        self.piper_model = piper_model

    def status(self) -> Dict[str, Optional[str]]:
        return {"stt": self.stt_bin, "tts": self.tts_bin}

    def transcribe_wav(self, wav_path: str) -> str:
        if not self.stt_bin:
            raise RuntimeError("No hay STT offline (instala whisper.cpp / whisper).")
        p = Path(wav_path)
        if not p.exists():
            raise FileNotFoundError(str(p))
        proc = subprocess.run([self.stt_bin, str(p)], text=True, capture_output=True, timeout=60, check=True)
        return proc.stdout.strip()

    def speak(self, text: str, out_wav: Optional[str] = None) -> bool:
        if not self.tts_bin:
            return False
        name = Path(self.tts_bin).name
        if name == "piper" and self.piper_model and out_wav:
            subprocess.run([self.tts_bin, "--model", self.piper_model, "--output_file", out_wav], input=text, text=True, timeout=30, check=True)
            return True
        subprocess.run([self.tts_bin, text], timeout=30, check=True)
        return True
