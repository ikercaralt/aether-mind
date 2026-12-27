"""
AETHER-MIND AI ENGINE — By Iker Caralt Amaro
Module: LLaMA-style Micro-Transformer Architecture, RoPE, RMSNorm & SwiGLU
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 512
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 344
    max_seq_len: int = 128
    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_factor = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm_factor * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 256, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"La dimensión de cabeza debe ser par para RoPE, recibida: {dim}")
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(1)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(1)
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope = rope

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.out_proj(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, rope)
        self.norm_ffn = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config.d_model, config.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        x = x + self.ffn(self.norm_ffn(x))
        return x


class AetherTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            dim=config.d_model // config.n_heads,
            max_seq_len=config.max_seq_len,
            base=config.rope_base,
        )
        self.layers = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.norm_out = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_out(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 40,
        temperature: float = 0.8,
        top_k: int = 25,
        top_p: float = 0.90,
        eos_id: Optional[int] = None,
    ) -> List[int]:
        self.eval()
        device = next(self.parameters()).device
        generated = list(prompt_ids)

        for _ in range(max_new_tokens):
            context = generated[-self.config.max_seq_len:]
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
            logits = self(input_ids)[0, -1, :] / max(temperature, 1e-4)

            if top_k > 0:
                values = torch.topk(logits, min(top_k, logits.size(-1))).values
                logits = logits.masked_fill(logits < values[-1], float("-inf"))

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumulative_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                logits[sorted_indices[remove]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_token)
            if eos_id is not None and next_token == eos_id:
                break

        return generated


def generate_synthetic_engineering_corpus() -> List[str]:
    corpus = [
        "CREATE_GEAR module=0.003 teeth=20 alpha=20.0 width=0.012 bore=0.005 mat=AISI_304",
        "CREATE_BOX dx=0.05 dy=0.05 dz=0.05 center=[0.0,0.0,0.0] mat=AL_6061",
        "CREATE_PLATE lx=0.10 ly=0.10 tz=0.008 holes_x=2 holes_y=2 radius=0.005",
        "CREATE_CYLINDER radius=0.025 height=0.060 res=36 mat=TI_6AL_4V",
        "CREATE_TUBE r_out=0.030 r_in=0.020 height=0.050 mat=ABS_POLYMER",
        "ROTATE_ENTITY id=gear_1 axis=Z angle=45.0",
        "TRANSLATE_ENTITY id=plate_0 tx=0.05 ty=0.0 tz=-0.004",
        "EXPORT_STL entity=gear_1 path=models/gear_iso.stl format=BINARY_VERIFIED",
        "CALCULATE_MASS entity=gear_1 volume_m3=5.82e-05 mass_kg=0.465 mat=AISI_304",
        "MOVE_ARM target=[0.35,0.20,0.40] solver=DLS damping=0.05 max_iters=40",
        "CALCULATE_JACOBIAN q=[0.0,-0.785,1.047,0.0,0.785,0.0] cond_num=3.42",
        "CALCULATE_TORQUES payload_n=-15.0 tau=[0.0,24.5,12.8,0.0,1.2,0.0]",
        "CHECK_WORKSPACE_LIMITS q_min=[-3.14,-3.14,-3.14] q_max=[3.14,3.14,3.14] status=SAFE",
        "class PIDController:\n    def __init__(self, kp, ki, kd, dt):\n        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt\n        self.prev_e = 0.0\n        self.integral = 0.0\n    def update(self, sp, pv):\n        e = sp - pv\n        self.integral += e * self.dt\n        der = (e - self.prev_e) / self.dt\n        self.prev_e = e\n        return self.kp*e + self.ki*self.integral + self.kd*der",
        "void pid_update(float sp, float pv, float dt) {\n    float e = sp - pv;\n    static float integ = 0.0f;\n    static float prev_e = 0.0f;\n    integ += e * dt;\n    float u = (1.5f * e) + (0.2f * integ) + (0.05f * (e - prev_e) / dt);\n    prev_e = e;\n    set_pwm(u);\n}",
        "struct VulcanTelemetryPacket {\n    float joint_pos_rad[6];\n    float motor_torques_nm[6];\n    float bus_voltage_v;\n    uint32_t timestamp_us;\n};",
        "CALCULATE_TRACE current=2.50 temp_rise=10.0 copper_oz=1.0 width_mm=0.84",
        "CALCULATE_TRACE current=5.00 temp_rise=15.0 copper_oz=2.0 width_mm=1.28",
        "CONFIGURE_BOARD mcu=ESP32_S3 clock_mhz=240 pins=[GPIO_4,GPIO_5,GPIO_18]",
        "CONFIGURE_BOARD mcu=STM32F401 clock_mhz=84 pins=[PA0,PB6,PB7]",
    ]
    return corpus * 4
