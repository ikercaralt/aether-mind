"""
AETHER-MIND AI ENGINE - By Iker Caralt Amaro
Module: Vision-Language-Action diffusion policy.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointCloudEncoder(nn.Module):
    """Simplified PointNet encoder for 3D geometry."""

    def __init__(self, in_channels: int = 3, out_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        features = self.mlp(points)
        global_features, _ = torch.max(features, dim=1)
        return global_features


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        rates = math.log(10000) / max(half_dim - 1, 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=x.device, dtype=x.dtype) * -rates
        )
        arguments = x[:, None] * frequencies[None, :]
        return torch.cat((arguments.sin(), arguments.cos()), dim=-1)


class DiffusionActionDenoiser1D(nn.Module):
    def __init__(
        self,
        action_dim: int = 6,
        horizon: int = 8,
        cond_dim: int = 128,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        time_dim = 32
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )
        self.input_proj = nn.Linear(action_dim, 64)
        self.cond_proj = nn.Linear(cond_dim, 64)
        self.block1 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
        )
        self.out_proj = nn.Linear(64, action_dim)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        del timestep
        batch_size, horizon, _ = noisy_action.shape
        if horizon != self.horizon:
            raise ValueError(f"Expected horizon {self.horizon}, received {horizon}")
        condition_embedding = self.cond_proj(condition).unsqueeze(1)
        features = self.input_proj(noisy_action) + condition_embedding
        residual = features.transpose(1, 2)
        residual = residual + self.block1(residual)
        predicted_noise = self.out_proj(residual.transpose(1, 2))
        if predicted_noise.shape[0] != batch_size:
            raise RuntimeError("Diffusion denoiser changed the batch dimension")
        return predicted_noise


class ActionDiffusionPolicy(nn.Module):
    """DDPM policy for continuous, multimodal action chunks."""

    def __init__(
        self,
        action_dim: int = 6,
        horizon: int = 8,
        diffusion_steps: int = 20,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_steps = diffusion_steps

        betas = torch.linspace(1e-4, 0.02, diffusion_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer(
            "sqrt_alphas_cumprod",
            torch.sqrt(alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.vision_encoder = PointCloudEncoder(in_channels=3, out_dim=64)
        self.lang_proj = nn.Linear(128, 64)
        self.denoiser = DiffusionActionDenoiser1D(
            action_dim=action_dim,
            horizon=horizon,
            cond_dim=128,
        )

    def _condition(
        self,
        point_cloud: torch.Tensor,
        lang_embed: torch.Tensor,
    ) -> torch.Tensor:
        vision_features = self.vision_encoder(point_cloud)
        language_features = self.lang_proj(lang_embed)
        return torch.cat([vision_features, language_features], dim=-1)

    def forward_loss(
        self,
        target_action_chunk: torch.Tensor,
        point_cloud: torch.Tensor,
        lang_embed: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = target_action_chunk.shape[0]
        device = target_action_chunk.device
        condition = self._condition(point_cloud, lang_embed)
        timestep = torch.randint(
            0,
            self.num_steps,
            (batch_size,),
            device=device,
        ).long()
        noise = torch.randn_like(target_action_chunk)
        sqrt_alpha = self.sqrt_alphas_cumprod[timestep].view(batch_size, 1, 1)
        sqrt_noise = self.sqrt_one_minus_alphas_cumprod[timestep].view(batch_size, 1, 1)
        noisy_action = sqrt_alpha * target_action_chunk + sqrt_noise * noise
        predicted_noise = self.denoiser(noisy_action, timestep.float(), condition)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample_trajectory(
        self,
        point_cloud: torch.Tensor,
        lang_embed: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = point_cloud.shape[0]
        device = point_cloud.device
        condition = self._condition(point_cloud, lang_embed)
        action = torch.randn(
            (batch_size, self.horizon, self.action_dim),
            device=device,
        )

        for step in reversed(range(self.num_steps)):
            timestep = torch.full(
                (batch_size,),
                step,
                device=device,
                dtype=torch.float32,
            )
            predicted_noise = self.denoiser(action, timestep, condition)
            beta = self.betas[step]
            alpha = self.alphas[step]
            alpha_bar = self.alphas_cumprod[step]
            mean = (
                1.0 / torch.sqrt(alpha)
            ) * (
                action
                - (beta / torch.sqrt(1.0 - alpha_bar)) * predicted_noise
            )
            if step > 0:
                previous_alpha_bar = self.alphas_cumprod[step - 1]
                variance = beta * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar)
                action = mean + torch.sqrt(variance) * torch.randn_like(action)
            else:
                action = mean

        return torch.clamp(action, -1.0, 1.0)
