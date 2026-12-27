"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Module: Group Relative Policy Optimization (GRPO) for Compiler-Guided Code RL
Eliminates the Critic network by computing normalized group advantages:
  A_i = (r_i - mean(r)) / (std(r) + eps)
Uses Schulman unbiased positive KL penalty against frozen reference policy.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .code_judge import JudgeResult
from .tokenizer import BPETokenizer
from .transformer_core import AetherTransformer


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 48
    temperature: float = 0.85
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    lr: float = 1e-4
    max_grad_norm: float = 1.0


@dataclass
class GRPOStepMetrics:
    loss: float
    kl_div: float
    mean_reward: float
    max_reward: float
    min_reward: float
    rewards: List[float]


class GRPOTrainer:
    """Optimizador GRPO sin red Crítico acoplado al Juez Automático RLVR."""

    def __init__(
        self,
        policy_model: AetherTransformer,
        tokenizer: BPETokenizer,
        config: GRPOConfig | None = None,
    ) -> None:
        self.policy = policy_model
        self.tokenizer = tokenizer
        self.config = config or GRPOConfig()

        # Copia congelada de referencia para regularización KL
        self.ref_policy = copy.deepcopy(policy_model)
        self.ref_policy.eval()
        for param in self.ref_policy.parameters():
            param.requires_grad_(False)

        self.optimizer = optim.AdamW(self.policy.parameters(), lr=self.config.lr, weight_decay=0.01)

    @staticmethod
    def _sequence_token_logprobs(model: AetherTransformer, seq_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Calcula log pi(a_t | s_t) únicamente sobre los tokens de la compleción."""
        logits = model(seq_ids[:, :-1])  # (1, T-1, V)
        targets = seq_ids[:, 1:]         # (1, T-1)
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # (1, T-1)
        start_idx = max(prompt_len - 1, 0)
        return gathered[0, start_idx:]

    def sample_group(self, prompt: str) -> Tuple[List[int], List[List[int]], List[str]]:
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        completions_ids: List[List[int]] = []
        completions_text: List[str] = []

        self.policy.eval()
        for _ in range(self.config.group_size):
            full_ids = self.policy.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_k=30,
                top_p=0.95,
                eos_id=self.tokenizer.eos_id,
            )
            gen_only = full_ids[len(prompt_ids):]
            completions_ids.append(full_ids)
            completions_text.append(self.tokenizer.decode(gen_only, skip_special_tokens=True))

        return prompt_ids, completions_ids, completions_text

    def compute_group_advantages(self, rewards: List[float]) -> torch.Tensor:
        r_t = torch.tensor(rewards, dtype=torch.float32)
        mean_r = r_t.mean()
        std_r = r_t.std(unbiased=False)
        if std_r < 1e-6:
            return torch.zeros_like(r_t)
        return (r_t - mean_r) / (std_r + 1e-6)

    def train_on_prompt(
        self,
        prompt: str,
        reward_fn: Callable[[str], JudgeResult],
    ) -> GRPOStepMetrics:
        device = next(self.policy.parameters()).device
        prompt_ids, full_seqs, texts = self.sample_group(prompt)

        results = [reward_fn(txt) for txt in texts]
        rewards = [res.reward for res in results]
        advantages = self.compute_group_advantages(rewards).to(device)

        prompt_len = len(prompt_ids)
        old_logprobs: List[torch.Tensor] = []
        ref_logprobs: List[torch.Tensor] = []

        with torch.no_grad():
            for seq in full_seqs:
                if len(seq) <= prompt_len:
                    old_logprobs.append(torch.zeros(0, device=device))
                    ref_logprobs.append(torch.zeros(0, device=device))
                    continue
                t_seq = torch.tensor([seq[-self.policy.config.max_seq_len:]], dtype=torch.long, device=device)
                eff_plen = max(prompt_len - max(0, len(seq) - self.policy.config.max_seq_len), 1)
                old_logprobs.append(self._sequence_token_logprobs(self.policy, t_seq, eff_plen).detach())
                ref_logprobs.append(self._sequence_token_logprobs(self.ref_policy, t_seq, eff_plen).detach())

        self.policy.train()
        total_loss = torch.tensor(0.0, device=device)
        total_kl = 0.0
        valid_groups = 0

        for i, seq in enumerate(full_seqs):
            if len(seq) <= prompt_len or old_logprobs[i].numel() == 0:
                continue
            t_seq = torch.tensor([seq[-self.policy.config.max_seq_len:]], dtype=torch.long, device=device)
            eff_plen = max(prompt_len - max(0, len(seq) - self.policy.config.max_seq_len), 1)
            new_lp = self._sequence_token_logprobs(self.policy, t_seq, eff_plen)

            log_ratio = torch.clamp(new_lp - old_logprobs[i], -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            adv_i = advantages[i]

            surr1 = ratio * adv_i
            surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_i
            pg_obj = torch.minimum(surr1, surr2)

            # Estimador positivo insesgado de KL (Schulman): exp(ref - new) - (ref - new) - 1
            delta_ref = torch.clamp(ref_logprobs[i] - new_lp, -10.0, 10.0)
            kl_per_tok = torch.exp(delta_ref) - delta_ref - 1.0

            seq_loss = -(pg_obj - self.config.kl_beta * kl_per_tok).mean()
            total_loss = total_loss + seq_loss
            total_kl += float(kl_per_tok.mean().item())
            valid_groups += 1

        if valid_groups > 0:
            loss = total_loss / float(valid_groups)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            loss_val = float(loss.item())
            mean_kl = total_kl / float(valid_groups)
        else:
            loss_val = 0.0
            mean_kl = 0.0

        return GRPOStepMetrics(
            loss=loss_val,
            kl_div=mean_kl,
            mean_reward=float(sum(rewards) / len(rewards)),
            max_reward=float(max(rewards)),
            min_reward=float(min(rewards)),
            rewards=rewards,
        )
