"""
Unified Verifiable Code Judge for RLVR (Shao et al., 2024) & Reflexion (Shinn et al., 2023).
Hardened Docker (--network=none, ro rootfs, inner timeout) + Clang++ ASan/UBSan + Pytest/Mypy.
"""

from __future__ import annotations
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

_BT = "`" * 3
_MAIN_RE = re.compile(r"\bint\s+main\s*\(")


def extract_code(text: str, language: str) -> str:
    tag = r"(?:cpp|c\+\+|cc|hpp)" if language.lower() in ("cpp", "c++", "cpp20") else (r"(?:c|h)" if language.lower() == "c" else r"(?:python|py)")
    m = re.search(_BT + tag + r"[ \t]*\r?\n(.*?)" + _BT, text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    mg = re.search(_BT + r"[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)" + _BT, text, re.DOTALL)
    return mg.group(1).strip() if mg else text.strip()


@dataclass
class JudgeVerdict:
    language: str
    backend: str
    compiled: bool
    tests_passed: bool
    clean_strict: bool
    reward: float
    diagnostics: str


class SandboxJudge:
    def __init__(self, docker_image: str = "aether-sandbox:latest", timeout_sec: float = 8.0) -> None:
        self.image = docker_image
        self.timeout_sec = timeout_sec
        self.docker_bin = shutil.which("docker")
        self.docker_ready = self._probe_docker()

    def _probe_docker(self) -> bool:
        if not self.docker_bin:
            return False
        return subprocess.run(
            [self.docker_bin, "image", "inspect", self.image],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4.0, check=False
        ).returncode == 0

    def _docker_cmd(self, workdir: Path) -> List[str]:
        assert self.docker_bin is not None
        return [
            self.docker_bin, "run", "--rm", "--network=none", "--read-only",
            "--tmpfs", "/tmp:rw,exec,size=128m", "--memory=256m", "--memory-swap=256m",
            "--cpus=1", "--pids-limit=64", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "-v", f"{workdir}:/work:ro", "-w", "/work", self.image,
        ]

    @staticmethod
    def _has_san_alert(out: str, rc: int) -> bool:
        keys = ("AddressSanitizer", "LeakSanitizer", "UndefinedBehaviorSanitizer", "runtime error:")
        return rc == 42 or any(k in out for k in keys)

    def judge(self, code: str, language: str, test_harness: str) -> JudgeVerdict:
        if language.lower() in ("cpp", "c++", "cpp20", "c"):
            return self.judge_cpp(code, test_harness)
        return self.judge_python(code, test_harness)

    def judge_cpp(self, code: str, test_harness: str) -> JudgeVerdict:
        src_clean = extract_code(code, "cpp")
        # Evita colision si el LLM incluyo main() ademas del harness
        use_harness = test_harness if not (_MAIN_RE.search(src_clean) and _MAIN_RE.search(test_harness)) else ""
        full_src = src_clean + ("\n\n" + use_harness + "\n" if use_harness else "\n")

        with tempfile.TemporaryDirectory(prefix="aether_cpp_") as td:
            wd = Path(td)
            src = wd / "candidate.cpp"
            src.write_text(full_src, encoding="utf-8")

            if self.docker_ready:
                sh = (
                    "clang++ -std=c++20 -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Werror "
                    "-fsanitize=address,undefined /work/candidate.cpp -o /tmp/cand_bin "
                    "|| { echo '__COMPILE_FAIL__'; exit 10; }; "
                    "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=42 "
                    "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1:exitcode=42 "
                    "timeout 5s /tmp/cand_bin"
                )
                backend = "docker-clang++-asan"
                try:
                    proc = subprocess.run(self._docker_cmd(wd) + ["bash", "-lc", sh], text=True, capture_output=True, timeout=self.timeout_sec + 3.0, check=False)
                except subprocess.TimeoutExpired:
                    return JudgeVerdict("cpp", backend, True, False, False, 0.0, "Timeout/bucle infinito detenido por Docker.")
            else:
                comp = shutil.which("clang++") or shutil.which("g++")
                if not comp:
                    return JudgeVerdict("cpp", "none", False, False, False, 0.0, "clang++/g++ no encontrado.")
                probe = wd / "p.cpp"; probe.write_text("int main(){return 0;}\n", encoding="utf-8")
                has_asan = subprocess.run([comp, "-fsanitize=address,undefined", str(probe), "-o", str(wd / "p")], capture_output=True, check=False).returncode == 0
                flags = [comp, "-std=c++20", "-O1", "-g", "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Werror"]
                if has_asan:
                    flags.append("-fsanitize=address,undefined")
                backend = f"local-{Path(comp).name}" + ("-asan" if has_asan else "-strict")
                c_proc = subprocess.run(flags + [str(src), "-o", str(wd / "cand")], text=True, capture_output=True, timeout=self.timeout_sec, check=False)
                if c_proc.returncode != 0:
                    return JudgeVerdict("cpp", backend, False, False, False, 0.0, (c_proc.stderr + "\n" + c_proc.stdout).strip())
                env = os.environ.copy()
                env["ASAN_OPTIONS"] = ("detect_leaks=1:" if sys.platform.startswith("linux") else "") + "halt_on_error=1:exitcode=42"
                env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1:exitcode=42"
                try:
                    proc = subprocess.run([str(wd / "cand")], text=True, capture_output=True, env=env, timeout=self.timeout_sec, check=False)
                except subprocess.TimeoutExpired:
                    return JudgeVerdict("cpp", backend, True, False, False, 0.0, "Timeout/bucle infinito.")

            out = (proc.stdout + "\n" + proc.stderr).strip()
            if "__COMPILE_FAIL__" in out or proc.returncode == 10:
                return JudgeVerdict("cpp", backend, False, False, False, 0.0, out.replace("__COMPILE_FAIL__", "").strip())
            if proc.returncode == 124:
                return JudgeVerdict("cpp", backend, True, False, False, 0.0, "Timeout interno (rc=124).")
            san_err = self._has_san_alert(out, proc.returncode)
            if proc.returncode == 0 and not san_err:
                note = "OK: tests + memoria limpia." if use_harness or not test_harness else "OK (aviso: tu codigo incluyo main() y omitio el harness)."
                return JudgeVerdict("cpp", backend, True, True, True, 1.0 if ("asan" in backend and (use_harness or not test_harness)) else 0.8, note)
            if san_err and "TESTS_PASSED" in out:
                return JudgeVerdict("cpp", backend, True, True, False, 0.8, f"ASan/UBSan:\n{out}")
            return JudgeVerdict("cpp", backend, True, False, not san_err, 0.3, out or f"rc={proc.returncode}")

    def judge_python(self, code: str, test_code: str) -> JudgeVerdict:
        src = extract_code(code, "python")
        try:
            ast.parse(src)
            ast.parse(test_code)
        except SyntaxError as exc:
            return JudgeVerdict("python", "ast", False, False, False, 0.0, f"SyntaxError: {exc}")

        with tempfile.TemporaryDirectory(prefix="aether_py_") as td:
            wd = Path(td)
            (wd / "candidate.py").write_text(src + "\n", encoding="utf-8")
            (wd / "test_candidate.py").write_text("from candidate import *\n\n" + test_code + "\n", encoding="utf-8")

            if self.docker_ready:
                sh = (
                    "PYTHONPATH=/work timeout 5s pytest -q -o cache_dir=/tmp/py_c --disable-warnings /work/test_candidate.py "
                    "|| { echo '__TFAIL__'; exit 20; }; "
                    "mypy --strict --ignore-missing-imports --cache-dir=/tmp/mp_c /work/candidate.py "
                    "|| { echo '__MFAIL__'; exit 21; }"
                )
                backend = "docker-pytest-mypy"
                try:
                    proc = subprocess.run(self._docker_cmd(wd) + ["bash", "-lc", sh], text=True, capture_output=True, timeout=self.timeout_sec + 3.0, check=False)
                except subprocess.TimeoutExpired:
                    return JudgeVerdict("python", backend, True, False, False, 0.0, "Timeout en Docker.")
                out = (proc.stdout + "\n" + proc.stderr).strip()
                if proc.returncode == 0:
                    return JudgeVerdict("python", backend, True, True, True, 1.0, "OK: Pytest + Mypy --strict.")
                if "__MFAIL__" in out or proc.returncode == 21:
                    return JudgeVerdict("python", backend, True, True, False, 0.8, out)
                return JudgeVerdict("python", backend, True, False, False, 0.3, out)

            pytest_bin, mypy_bin = shutil.which("pytest"), shutil.which("mypy")
            env = os.environ.copy(); env["PYTHONPATH"] = str(wd)
            t_cmd = [pytest_bin, "-q", "--disable-warnings", str(wd / "test_candidate.py")] if pytest_bin else [sys.executable, str(wd / "test_candidate.py")]
            try:
                t_proc = subprocess.run(t_cmd, text=True, capture_output=True, env=env, timeout=self.timeout_sec, check=False)
            except subprocess.TimeoutExpired:
                return JudgeVerdict("python", "local", True, False, False, 0.0, "Timeout en tests.")
            if t_proc.returncode != 0:
                return JudgeVerdict("python", "local", True, False, False, 0.3, (t_proc.stdout + "\n" + t_proc.stderr).strip())
            if mypy_bin:
                m_proc = subprocess.run([mypy_bin, "--strict", "--ignore-missing-imports", str(wd / "candidate.py")], text=True, capture_output=True, timeout=self.timeout_sec, check=False)
                if m_proc.returncode != 0:
                    return JudgeVerdict("python", "local-pytest-mypy", True, True, False, 0.8, m_proc.stdout.strip())
                return JudgeVerdict("python", "local-pytest-mypy", True, True, True, 1.0, "OK: Pytest + Mypy --strict.")
            return JudgeVerdict("python", "local-pytest", True, True, True, 0.9, "OK: tests pasados (sin mypy).")
