"""Unified L8 Regression Runner: executes every suite + paths.py + PyInstaller .spec validation."""

from __future__ import annotations
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aether_mind import paths


def _check_paths_and_spec() -> None:
    with tempfile.TemporaryDirectory() as td:
        old = os.environ.get("AETHER_HOME")
        os.environ["AETHER_HOME"] = td
        try:
            assert paths.user_data_dir() == Path(td).resolve()
            assert paths.projects_dir().exists()
            assert paths.inbox_dir().exists()
            assert paths.export_dir().exists()
        finally:
            if old is None:
                os.environ.pop("AETHER_HOME", None)
            else:
                os.environ["AETHER_HOME"] = old

    spec_file = ROOT / "aether_mind.spec"
    assert spec_file.exists(), "Falta aether_mind.spec"
    compile(spec_file.read_text(encoding="utf-8"), str(spec_file), "exec")


def main() -> int:
    print("=" * 78)
    print(" AETHER-MIND UNIFIED REGRESSION RUNNER — By Iker Caralt Amaro")
    print("=" * 78)

    t0 = time.perf_counter()
    _check_paths_and_spec()
    print(f"[PASS] paths_and_spec ({(time.perf_counter() - t0) * 1000:.0f} ms)")

    suites = [
        "verify_engineering_pack.py",
        "verify_ui_upgrade.py",
        "verify_omnipresent.py",
        "verify_desktop_app.py",
    ]
    ran = 0
    failed: list[str] = []

    with tempfile.TemporaryDirectory(prefix="aether_test_home_") as td:
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["AETHER_HOME"] = td
        env["AETHER_NO_3D"] = "1"

        for rel in suites:
            sp = ROOT / rel
            if not sp.exists():
                print(f"[SKIP] {rel} (no presente)")
                continue
            ran += 1
            st = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(sp)],
                cwd=str(ROOT),
                env=env,
                text=True,
                capture_output=True,
                timeout=90,
                check=False,
            )
            ms = (time.perf_counter() - st) * 1000.0
            if proc.returncode == 0:
                print(f"[PASS] {rel} ({ms:.0f} ms)")
            else:
                failed.append(rel)
                print(f"[FAIL] {rel} ({ms:.0f} ms, rc={proc.returncode})")
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()[-12:]
                for ln in tail:
                    print(f"       {ln}")

    print("=" * 78)
    if failed:
        print(f" FALLO: {len(failed)}/{ran} suites con errores: {failed}")
        return 1
    print(f" OK: {ran} suites + paths/spec verificados sin regresiones.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
