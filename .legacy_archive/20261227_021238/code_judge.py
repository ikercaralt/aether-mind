"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Module: Automated Verifiable Code Judge (GCC/Clang -Werror + ASan, Pytest/Ruff/Mypy, Docker)
Graded Rewards:
  0.0 = Does not compile / syntax error
  0.3 = Compiles but fails tests
  0.8 = Passes tests with ASan / sanitizer / linter warnings
  1.0 = Passes tests cleanly with ZERO ASan memory leaks & strict checks
"""

from __future__ import annotations
import ast
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class JudgeResult:
    language: str
    compiled: bool
    tests_passed: bool
    sanitizer_clean: bool
    reward: float
    diagnostics: str
    command_used: str = ""
    used_docker: bool = False
    linter_notes: List[str] = field(default_factory=list)


class AutomatedCodeJudge:
    """Evaluador automático sin intervención humana con recompensa graduada RLVR."""

    def __init__(self, timeout_sec: float = 5.0, prefer_docker: bool = False, docker_image: str = "gcc:13") -> None:
        self.timeout_sec = timeout_sec
        self.prefer_docker = prefer_docker and (shutil.which("docker") is not None)
        self.docker_image = docker_image
        self.c_compiler = shutil.which("clang") or shutil.which("gcc")
        self.cpp_compiler = shutil.which("clang++") or shutil.which("g++")
        self.has_ruff = shutil.which("ruff") is not None
        self.has_mypy = shutil.which("mypy") is not None
        self.has_pytest = shutil.which("pytest") is not None

    def _run_cmd(self, cmd: List[str], cwd: Path, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            check=False,
        )

    def _supports_asan(self, compiler: str, is_cpp: bool, workdir: Path) -> bool:
        probe = workdir / ("probe.cpp" if is_cpp else "probe.c")
        probe_bin = workdir / "probe_bin"
        probe.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        try:
            res = subprocess.run(
                [compiler, "-fsanitize=address", str(probe), "-o", str(probe_bin)],
                cwd=str(workdir),
                text=True,
                capture_output=True,
                timeout=max(self.timeout_sec * 6.0, 30.0),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return res.returncode == 0

    def _asan_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        if sys.platform.startswith("linux"):
            env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:exitcode=42"
        else:
            env["ASAN_OPTIONS"] = "halt_on_error=1:exitcode=42"
        return env

    def _has_asan_error(self, proc: subprocess.CompletedProcess[str]) -> bool:
        combined = (proc.stderr or "") + (proc.stdout or "")
        markers = ("AddressSanitizer", "LeakSanitizer", "SUMMARY: AddressSanitizer", "ERROR: LeakSanitizer", "runtime error:")
        return proc.returncode == 42 or any(m in combined for m in markers)

    def judge_c_cpp(self, source_code: str, test_harness: str = "", language: str = "cpp") -> JudgeResult:
        is_cpp = language.lower() in ("cpp", "c++", "cpp20", "c++20")
        compiler = self.cpp_compiler if is_cpp else self.c_compiler
        if not compiler and not self.prefer_docker:
            return JudgeResult(
                language=language, compiled=False, tests_passed=False, sanitizer_clean=False,
                reward=0.0, diagnostics="No se detectó GCC ni Clang en el sistema."
            )

        with tempfile.TemporaryDirectory(prefix="aether_judge_") as td:
            workdir = Path(td)
            ext = ".cpp" if is_cpp else ".c"
            src_path = workdir / f"candidate{ext}"
            bin_path = workdir / "candidate_bin"

            full_code = source_code + ("\n\n" + test_harness if test_harness else "")
            src_path.write_text(full_code, encoding="utf-8")

            std_flag = "-std=c++20" if is_cpp else "-std=c11"
            base_flags = [std_flag, "-O2", "-Wall", "-Wextra", "-Werror", "-g"]

            if self.prefer_docker:
                dock_comp = "g++" if is_cpp else "gcc"
                cmd = [
                    "docker", "run", "--rm", "--network=none", "--memory=256m", "--cpus=1",
                    "-v", f"{workdir}:/work", "-w", "/work", self.docker_image,
                    "bash", "-lc",
                    f"{dock_comp} {' '.join(base_flags)} -fsanitize=address candidate{ext} -o candidate_bin && "
                    f"ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=42 ./candidate_bin"
                ]
                try:
                    proc = self._run_cmd(cmd, cwd=workdir)
                except subprocess.TimeoutExpired:
                    return JudgeResult(language, True, False, False, 0.3, "Timeout en ejecución Docker.", " ".join(cmd), True)

                if proc.returncode != 0:
                    diag = (proc.stderr or "") + (proc.stdout or "")
                    if "error:" in diag.lower() and not bin_path.exists():
                        return JudgeResult(language, False, False, False, 0.0, diag.strip(), " ".join(cmd), True)
                    asan_fail = self._has_asan_error(proc)
                    if asan_fail and "PASS" in diag:
                        return JudgeResult(language, True, True, False, 0.8, diag.strip(), " ".join(cmd), True)
                    return JudgeResult(language, True, False, not asan_fail, 0.3, diag.strip(), " ".join(cmd), True)
                return JudgeResult(language, True, True, True, 1.0, "OK: -Werror + ASan/LSan limpio (Docker).", " ".join(cmd), True)

            assert compiler is not None
            asan_enabled = self._supports_asan(compiler, is_cpp, workdir)
            compile_cmd = [compiler] + base_flags
            if asan_enabled:
                compile_cmd.append("-fsanitize=address")
            compile_cmd += [str(src_path), "-o", str(bin_path)]

            try:
                c_proc = self._run_cmd(compile_cmd, cwd=workdir)
            except subprocess.TimeoutExpired:
                return JudgeResult(language, False, False, False, 0.0, "Timeout en compilación.", " ".join(compile_cmd))

            if c_proc.returncode != 0:
                diag = ((c_proc.stderr or "") + "\n" + (c_proc.stdout or "")).strip()
                return JudgeResult(language, False, False, False, 0.0, diag, " ".join(compile_cmd))

            try:
                r_proc = self._run_cmd([str(bin_path)], cwd=workdir, env=self._asan_env())
            except subprocess.TimeoutExpired:
                return JudgeResult(language, True, False, False, 0.3, "Timeout en ejecución de tests.", " ".join(compile_cmd))

            run_out = ((r_proc.stderr or "") + "\n" + (r_proc.stdout or "")).strip()
            asan_error = self._has_asan_error(r_proc)

            if r_proc.returncode == 0 and not asan_error:
                note = "ASan limpio (cero fugas/UB)." if asan_enabled else "Compilación estricta -Werror limpia (ASan no disponible)."
                reward = 1.0 if asan_enabled else 0.9
                return JudgeResult(language, True, True, asan_enabled, reward, f"OK: {note}", " ".join(compile_cmd))

            if asan_error:
                # Si los tests imprimieron PASS pero ASan detectó fuga de memoria o use-after-free => 0.8
                tests_ok = ("TESTS_PASSED" in run_out)
                reward = 0.8 if tests_ok else 0.3
                return JudgeResult(language, True, tests_ok, False, reward, f"ASan ALERT:\n{run_out}", " ".join(compile_cmd))

            return JudgeResult(language, True, False, True, 0.3, f"Fallo en tests (rc={r_proc.returncode}):\n{run_out}", " ".join(compile_cmd))

    def judge_python(self, source_code: str, test_code: str = "") -> JudgeResult:
        try:
            ast.parse(source_code)
            if test_code:
                ast.parse(test_code)
        except SyntaxError as exc:
            return JudgeResult("python", False, False, False, 0.0, f"SyntaxError: {exc}")

        with tempfile.TemporaryDirectory(prefix="aether_pyjudge_") as td:
            workdir = Path(td)
            mod_path = workdir / "candidate.py"
            test_path = workdir / "test_candidate.py"
            mod_path.write_text(source_code, encoding="utf-8")

            linter_notes: List[str] = []
            lint_clean = True

            if self.has_ruff:
                r_ruff = self._run_cmd(["ruff", "check", str(mod_path)], cwd=workdir)
                if r_ruff.returncode != 0:
                    lint_clean = False
                    linter_notes.append(f"Ruff: {r_ruff.stdout.strip()}")

            if self.has_mypy:
                r_mypy = self._run_cmd(["mypy", "--strict", str(mod_path)], cwd=workdir)
                if r_mypy.returncode != 0:
                    lint_clean = False
                    linter_notes.append(f"Mypy: {r_mypy.stdout.strip()}")

            if test_code:
                indented_test = "\n".join(
                    ("    " + line if line.strip() else "")
                    for line in test_code.strip().splitlines()
                )
                test_path.write_text(
                    "from candidate import *\n\n"
                    "def test_candidate() -> None:\n"
                    f"{indented_test}\n",
                    encoding="utf-8",
                )
                if self.has_pytest:
                    cmd = ["pytest", "-q", str(test_path)]
                else:
                    cmd = [sys.executable, str(test_path)]
                try:
                    t_proc = self._run_cmd(cmd, cwd=workdir)
                except subprocess.TimeoutExpired:
                    return JudgeResult("python", True, False, False, 0.3, "Timeout en tests Python.", " ".join(cmd), linter_notes=linter_notes)

                if t_proc.returncode != 0:
                    diag = ((t_proc.stdout or "") + "\n" + (t_proc.stderr or "")).strip()
                    return JudgeResult("python", True, False, lint_clean, 0.3, diag, " ".join(cmd), linter_notes=linter_notes)
            else:
                cmd = [sys.executable, "-m", "py_compile", str(mod_path)]
                t_proc = self._run_cmd(cmd, cwd=workdir)
                if t_proc.returncode != 0:
                    return JudgeResult("python", False, False, False, 0.0, t_proc.stderr.strip(), " ".join(cmd))

            reward = 1.0 if lint_clean else 0.8
            diag = "OK: Pytest + Ruff/Mypy limpios." if lint_clean else "Tests OK con avisos de tipado/estilo:\n" + "\n".join(linter_notes)
            return JudgeResult("python", True, True, lint_clean, reward, diag, " ".join(cmd), linter_notes=linter_notes)
