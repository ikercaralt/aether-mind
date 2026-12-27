"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Module: Cross-Language Python -> Modern C++20/23 Golden Pair Synthesizer & Benchmarker
Verifies numerical equivalence on identical inputs and logs real CPU speedup.
"""

from __future__ import annotations
import json
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List


@dataclass
class GoldenPair:
    task_id: str
    description: str
    python_code: str
    cpp20_code: str
    python_ms: float
    cpp20_ms: float
    speedup_x: float
    output_verified: bool


BENCHMARK_SPECS = [
    {
        "task_id": "dot_product_sum",
        "description": "Producto escalar sobre 200,000 elementos en doble precisión sin dependencias externas.",
        "python_code": (
            "def compute_kernel(n: int) -> float:\n"
            "    acc = 0.0\n"
            "    for i in range(n):\n"
            "        a = (i % 97) * 0.01\n"
            "        b = (i % 89) * 0.02\n"
            "        acc += a * b\n"
            "    return acc\n"
        ),
        "cpp20_code": (
            "#include <cstdint>\n"
            "#include <iomanip>\n"
            "#include <iostream>\n"
            "#include <chrono>\n"
            "double compute_kernel(int64_t n) noexcept {\n"
            "    double acc = 0.0;\n"
            "    for (int64_t i = 0; i < n; ++i) {\n"
            "        double a = static_cast<double>(i % 97) * 0.01;\n"
            "        double b = static_cast<double>(i % 89) * 0.02;\n"
            "        acc += a * b;\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "int main() {\n"
            "    constexpr int64_t N = 200000;\n"
            "    auto t0 = std::chrono::high_resolution_clock::now();\n"
            "    volatile double res = compute_kernel(N);\n"
            "    auto t1 = std::chrono::high_resolution_clock::now();\n"
            "    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();\n"
            "    std::cout << std::setprecision(12) << res << ' ' << ms << '\\n';\n"
            "    return 0;\n"
            "}\n"
        ),
        "n": 200000,
    },
    {
        "task_id": "running_variance_welford",
        "description": "Cálculo numéricamente estable de varianza acumulada mediante algoritmo de Welford.",
        "python_code": (
            "def compute_kernel(n: int) -> float:\n"
            "    mean = 0.0\n"
            "    m2 = 0.0\n"
            "    for i in range(1, n + 1):\n"
            "        x = (i % 101) * 0.1\n"
            "        delta = x - mean\n"
            "        mean += delta / i\n"
            "        m2 += delta * (x - mean)\n"
            "    return m2 / n\n"
        ),
        "cpp20_code": (
            "#include <cstdint>\n"
            "#include <iomanip>\n"
            "#include <iostream>\n"
            "#include <chrono>\n"
            "double compute_kernel(int64_t n) noexcept {\n"
            "    double mean = 0.0;\n"
            "    double m2 = 0.0;\n"
            "    for (int64_t i = 1; i <= n; ++i) {\n"
            "        double x = static_cast<double>(i % 101) * 0.1;\n"
            "        double delta = x - mean;\n"
            "        mean += delta / static_cast<double>(i);\n"
            "        m2 += delta * (x - mean);\n"
            "    }\n"
            "    return m2 / static_cast<double>(n);\n"
            "}\n"
            "int main() {\n"
            "    constexpr int64_t N = 200000;\n"
            "    auto t0 = std::chrono::high_resolution_clock::now();\n"
            "    volatile double res = compute_kernel(N);\n"
            "    auto t1 = std::chrono::high_resolution_clock::now();\n"
            "    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();\n"
            "    std::cout << std::setprecision(12) << res << ' ' << ms << '\\n';\n"
            "    return 0;\n"
            "}\n"
        ),
        "n": 200000,
    },
]


class SyntheticPairGenerator:
    """Ejecuta y certifica pares Python -> C++20 guardando solo traducciones verificadas."""

    def __init__(self) -> None:
        self.cpp_compiler = shutil.which("clang++") or shutil.which("g++")

    def generate_and_verify(self, output_jsonl: str = "datasets/golden_pairs.jsonl") -> List[GoldenPair]:
        if not self.cpp_compiler:
            raise RuntimeError("Se requiere g++ o clang++ para verificar los pares C++20.")

        golden: List[GoldenPair] = []
        with tempfile.TemporaryDirectory(prefix="aether_pairs_") as td:
            workdir = Path(td)
            for spec in BENCHMARK_SPECS:
                ns: dict = {}
                exec(spec["python_code"], ns)
                py_fn = ns["compute_kernel"]

                t0 = time.perf_counter()
                py_val = float(py_fn(spec["n"]))
                py_ms = (time.perf_counter() - t0) * 1000.0

                cpp_src = workdir / f"{spec['task_id']}.cpp"
                cpp_bin = workdir / f"{spec['task_id']}_bin"
                cpp_src.write_text(spec["cpp20_code"], encoding="utf-8")

                comp = subprocess.run(
                    [self.cpp_compiler, "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", str(cpp_src), "-o", str(cpp_bin)],
                    capture_output=True, text=True, check=False
                )
                if comp.returncode != 0:
                    continue

                run = subprocess.run([str(cpp_bin)], capture_output=True, text=True, check=False, timeout=5.0)
                if run.returncode != 0:
                    continue

                parts = run.stdout.strip().split()
                if len(parts) != 2:
                    continue

                cpp_val = float(parts[0])
                cpp_ms = max(float(parts[1]), 1e-4)
                verified = math.isclose(py_val, cpp_val, rel_tol=1e-9, abs_tol=1e-9)
                speedup = py_ms / cpp_ms

                if verified:
                    golden.append(GoldenPair(
                        task_id=spec["task_id"],
                        description=spec["description"],
                        python_code=spec["python_code"],
                        cpp20_code=spec["cpp20_code"],
                        python_ms=round(py_ms, 4),
                        cpp20_ms=round(cpp_ms, 4),
                        speedup_x=round(speedup, 2),
                        output_verified=True,
                    ))

        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for item in golden:
                rec = {
                    "messages": [
                        {"role": "system", "content": "Traduce y optimiza Python a C++20 sin dependencias ni errores."},
                        {"role": "user", "content": f"{item.description}\n```python\n{item.python_code}```"},
                        {"role": "assistant", "content": f"```cpp\n{item.cpp20_code}```"},
                    ],
                    "metrics": asdict(item),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return golden
