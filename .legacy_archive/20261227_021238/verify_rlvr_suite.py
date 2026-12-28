"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Automated Verification: Code Judge (-Werror + ASan), GRPO, Synthetic Pairs, AST Pruner & QLoRA
"""

from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from aether_mind.code_judge import AutomatedCodeJudge, JudgeResult
from aether_mind.rlvr_grpo_trainer import GRPOConfig, GRPOTrainer
from aether_mind.synthetic_pairs import SyntheticPairGenerator
from aether_mind.ast_context_pruner import ASTContextPruner
from aether_mind.tokenizer import BPETokenizer
from aether_mind.transformer_core import AetherTransformer, ModelConfig


def main() -> int:
    print("=" * 80)
    print(" AETHER-MIND RLVR & CODING JUDGE SUITE — By Iker Caralt Amaro")
    print("=" * 80)

    judge = AutomatedCodeJudge()

    # 1. Juez C++ (-Wall -Wextra -Werror + ASan)
    print("\n[1/5] Juez Automático C++ (-Werror + AddressSanitizer)...")
    broken_cpp = "int main() { int x = 'a' + ; return 0; }"
    r_broken = judge.judge_c_cpp(broken_cpp, language="cpp")
    assert r_broken.reward == 0.0 and not r_broken.compiled, f"Esperado 0.0, obtenido {r_broken.reward}"

    fail_test_cpp = "#include <cassert>\nint add(int a, int b){return a-b;}\nint main(){assert(add(2,3)==5); return 0;}"
    r_fail = judge.judge_c_cpp(fail_test_cpp, language="cpp")
    assert r_fail.reward == 0.3 and r_fail.compiled and not r_fail.tests_passed, f"Esperado 0.3, obtenido {r_fail.reward}"

    leak_cpp = (
        "#include <iostream>\n"
        "int main(){ int* p = new int[16]; p[0] = 7; std::cout << \"TESTS_PASSED \" << p[0] << '\\n'; return 0; }"
    )
    r_leak = judge.judge_c_cpp(leak_cpp, language="cpp")

    clean_cpp = (
        "#include <memory>\n#include <cassert>\n"
        "int main(){ auto p = std::make_unique<int[]>(16); p[0] = 7; assert(p[0]==7); return 0; }"
    )
    r_clean = judge.judge_c_cpp(clean_cpp, language="cpp")
    assert r_clean.compiled and r_clean.tests_passed and r_clean.reward >= 0.9, f"Esperado >=0.9, obtenido {r_clean.reward}: {r_clean.diagnostics}"
    print(f" -> broken={r_broken.reward} | test_fail={r_fail.reward} | leak_or_asan={r_leak.reward} | clean={r_clean.reward} (ASan={r_clean.sanitizer_clean}) PASS.")

    # 2. Juez Python (AST + Pytest/Ruff/Mypy)
    print("[2/5] Juez Automático Python (AST + Pytest/Ruff/Mypy)...")
    py_ok = "def square(x: int) -> int:\n    return x * x\n"
    py_test = "assert square(5) == 25\n"
    r_py = judge.judge_python(py_ok, py_test)
    assert r_py.compiled and r_py.tests_passed and r_py.reward >= 0.8, f"Fallo Python judge: {r_py.diagnostics}"
    print(f" -> Python judge reward={r_py.reward} ({r_py.diagnostics.splitlines()[0]}) PASS.")

    # 3. Entrenador RLVR con GRPO (sin Crítico)
    print("[3/5] Entrenador GRPO (Group Relative Policy Optimization + KL Schulman)...")
    tok = BPETokenizer()
    tok.train(["def add(a,b): return a+b", "int add(int a, int b) { return a + b; }"], target_vocab_size=128)
    cfg = ModelConfig(vocab_size=tok.vocab_size(), d_model=64, n_heads=4, n_layers=2, d_ff=160, max_seq_len=64)
    model = AetherTransformer(cfg)
    grpo = GRPOTrainer(model, tok, GRPOConfig(group_size=4, max_new_tokens=16))

    def mock_rlvr_reward(text: str) -> JudgeResult:
        score = 1.0 if ("return" in text and "+" in text) else (0.3 if len(text) > 2 else 0.0)
        return JudgeResult("cpp", score >= 0.3, score >= 0.8, score == 1.0, score, "mock")

    m = grpo.train_on_prompt("int add(", mock_rlvr_reward)
    assert not torch.isnan(torch.tensor(m.loss)) and not torch.isnan(torch.tensor(m.kl_div))
    print(f" -> GRPO loss={m.loss:.4f} | KL={m.kl_div:.4f} | rewards={m.rewards} PASS.")

    # 4. Datos Sintéticos Python -> C++20 con verificación de salida y Speedup
    print("[4/5] Generador de Pares Cruzados Python <-> C++20 (-O3)...")
    pair_gen = SyntheticPairGenerator()
    pairs = pair_gen.generate_and_verify("datasets/golden_pairs.jsonl")
    assert len(pairs) >= 1 and Path("datasets/golden_pairs.jsonl").exists(), "No se generaron pares dorados."
    for p in pairs:
        assert p.output_verified
        print(f" -> {p.task_id}: Python={p.python_ms:.2f} ms | C++20={p.cpp20_ms:.4f} ms | Speedup={p.speedup_x:.1f}x")

    # 5. Podador de Contexto AST / Tree-sitter (>80% reducción en archivos reales)
    print("[5/5] Podador de Contexto AST / Tree-sitter y Receta QLoRA Unsloth...")
    heavy_cpp = (
        "#include <vector>\n#include <memory>\n"
        "struct RigidState {\n  double q[6];\n  double dq[6];\n};\n"
        "class TrajectorySolver {\n"
        "public:\n"
        "  double solveStep(const RigidState& s, double dt);\n"
        "  void reset() {\n"
        + ("    double tmp = 0.0; tmp += 1.0; tmp *= 0.5;\n" * 20)
        + "  }\n};\n"
        "double integrateEnergy(const std::vector<double>& vals) {\n"
        + ("  double acc = 0.0; for (auto v : vals) { acc += v * v; }\n" * 20)
        + "  return 0.0;\n}\n"
    )
    pruner = ASTContextPruner()
    rep = pruner.prune_cpp(heavy_cpp)
    assert rep.reduction_pct >= 80.0, f"Reducción esperada >=80%, obtenida {rep.reduction_pct}%"
    print(f" -> C++ prune ({rep.backend}): {rep.original_chars} -> {rep.pruned_chars} chars (-{rep.reduction_pct:.1f}%) PASS.")

    dry = subprocess.run([sys.executable, "scripts/train_qlora_unsloth.py", "--dry-run"], capture_output=True, text=True, check=True)
    qlora_cfg = json.loads(dry.stdout)
    assert qlora_cfg["load_in_4bit"] is True and "Qwen2.5-Coder-7B" in qlora_cfg["model_name"]
    print(f" -> QLoRA Unsloth config OK: {qlora_cfg['model_name']} (4-bit, LoRA r={qlora_cfg['lora']['r']}) PASS.")

    print("\n" + "=" * 80)
    print(" SUITE RLVR + JUEZ + GRPO + PARES + AST + QLORA CERTIFICADA (0 ERRORES)")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
