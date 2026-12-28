"""Reflexion loop (Shinn et al., 2023): generates code, runs SandboxJudge, repairs from exact compiler/ASan errors."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List

from .sandbox_judge import JudgeVerdict, SandboxJudge


@dataclass
class ReflexionAttempt:
    attempt: int
    code: str
    verdict: JudgeVerdict


@dataclass
class ReflexionOutcome:
    best_code: str
    best_reward: float
    solved: bool
    history: List[ReflexionAttempt] = field(default_factory=list)


class ReflexionCoder:
    def __init__(self, generate_fn: Callable[[str], str], judge: SandboxJudge) -> None:
        self.generate_fn = generate_fn
        self.judge = judge

    def solve(self, task_prompt: str, language: str, test_harness: str, max_attempts: int = 3) -> ReflexionOutcome:
        history: List[ReflexionAttempt] = []
        best_code = ""
        best_reward = -1.0
        prompt = task_prompt

        for idx in range(1, max_attempts + 1):
            code = self.generate_fn(prompt)
            verdict = self.judge.judge(code, language, test_harness)
            history.append(ReflexionAttempt(idx, code, verdict))

            if verdict.reward > best_reward:
                best_reward = verdict.reward
                best_code = code

            if verdict.reward >= 0.9:
                return ReflexionOutcome(best_code, best_reward, True, history)

            prompt = (
                f"{task_prompt}\n\n"
                f"El intento anterior fallo con recompensa {verdict.reward:.1f}.\n"
                f"Errores exactos del verificador ({verdict.backend}):\n{verdict.diagnostics[:1500]}\n"
                f"Corrige el error y devuelve UNICAMENTE la implementacion completa."
            )

        return ReflexionOutcome(best_code, best_reward, best_reward >= 0.9, history)
