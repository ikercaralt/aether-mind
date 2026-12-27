"""
Data Flywheel (DPO/RLVR pairs from Reflexion fixes) & Unbiased pass@k Benchmark (Chen et al., 2021).
"""

from __future__ import annotations
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional

from .paths import user_data_dir
from .sandbox_judge import SandboxJudge


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Estimador insesgado pass@k = 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k = min(k, n)
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


class FlywheelStore:
    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path) if path else (user_data_dir() / "datasets" / "flywheel.jsonl")

    def record_fix(self, task: str, language: str, rejected_code: str, error_msg: str, chosen_code: str, reward: float) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "prompt": task,
            "language": language,
            "rejected": rejected_code,
            "error_feedback": error_msg[:1000],
            "chosen": chosen_code,
            "reward": reward,
            "ts": int(time.time()),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def count(self) -> int:
        if not self.path.exists():
            return 0
        return sum(1 for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip())


@dataclass
class EvalSummary:
    model_name: str
    tasks: int
    n_samples: int
    pass_at_1: float
    pass_at_k: float
    compile_rate: float
    clean_strict_rate: float
    mean_latency_ms: float


class EvalHarness:
    def __init__(self, judge: SandboxJudge, dataset_path: str = "datasets/rlvr_prompts.jsonl") -> None:
        self.judge = judge
        self.dataset_path = Path(dataset_path)

    def run(self, model_name: str, sample_fn: Callable[[str], str], n_samples: int = 2, k: int = 2, out_json: Optional[str] = "models/eval_report.json") -> EvalSummary:
        rows = [json.loads(ln) for ln in self.dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        p1_list: List[float] = []
        pk_list: List[float] = []
        compiled_cnt = 0
        clean_cnt = 0
        total_attempts = 0
        latencies: List[float] = []

        for r in rows:
            c_pass = 0
            for _ in range(n_samples):
                t0 = time.perf_counter()
                code = sample_fn(r["prompt"])
                latencies.append((time.perf_counter() - t0) * 1000.0)
                v = self.judge.judge(code, r["language"], r["test_harness"])
                total_attempts += 1
                if v.compiled:
                    compiled_cnt += 1
                if v.tests_passed:
                    c_pass += 1
                if v.clean_strict and v.tests_passed:
                    clean_cnt += 1
            p1_list.append(compute_pass_at_k(n_samples, c_pass, 1))
            pk_list.append(compute_pass_at_k(n_samples, c_pass, k))

        summary = EvalSummary(
            model_name=model_name,
            tasks=len(rows),
            n_samples=n_samples,
            pass_at_1=round(sum(p1_list) / max(len(p1_list), 1), 4),
            pass_at_k=round(sum(pk_list) / max(len(pk_list), 1), 4),
            compile_rate=round(compiled_cnt / max(total_attempts, 1), 4),
            clean_strict_rate=round(clean_cnt / max(total_attempts, 1), 4),
            mean_latency_ms=round(sum(latencies) / max(len(latencies), 1), 2),
        )
        if out_json:
            op = Path(out_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        return summary
