"""
AETHER-MIND ZENITH KERNEL - By Iker Caralt Amaro
Online liquid synaptic plasticity.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class LiquidPlasticSynapseLayer(nn.Module):
    """Liquid state neuron with decaying Hebbian synaptic traces."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tau: float = 0.02,
        eta: float = 0.05,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Feature dimensions must be positive")
        if tau <= 0.0:
            raise ValueError("tau must be positive")

        self.in_features = in_features
        self.out_features = out_features
        self.tau = float(tau)
        self.eta = float(eta)
        self.w_base = nn.Parameter(
            torch.randn(out_features, in_features)
            * (1.0 / np.sqrt(in_features))
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer(
            "synaptic_traces",
            torch.zeros(out_features, in_features),
        )
        self.register_buffer(
            "hidden_state",
            torch.zeros(1, out_features),
        )

    def reset_state(self) -> None:
        self.synaptic_traces.zero_()
        self.hidden_state.zero_()

    def forward_step(
        self,
        input_vector: torch.Tensor,
        dt: float = 0.005,
    ) -> torch.Tensor:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if input_vector.shape[-1] != self.in_features:
            raise ValueError("Input dimension does not match the synapse layer")
        if input_vector.shape[0] != self.hidden_state.shape[0]:
            self.hidden_state = torch.zeros(
                input_vector.shape[0],
                self.out_features,
                dtype=input_vector.dtype,
                device=input_vector.device,
            )

        effective_weight = self.w_base + self.eta * self.synaptic_traces
        current = (
            torch.matmul(input_vector, effective_weight.t())
            + self.bias
        )
        derivative = (
            -self.hidden_state + torch.tanh(current)
        ) / self.tau
        self.hidden_state = self.hidden_state + dt * derivative

        with torch.no_grad():
            correlation = torch.matmul(
                self.hidden_state.transpose(0, 1),
                input_vector,
            )
            self.synaptic_traces = torch.clamp(
                0.98 * self.synaptic_traces + 0.02 * correlation,
                -1.5,
                1.5,
            )

        return self.hidden_state


class ContinuousAdaptiveMotorController(nn.Module):
    def __init__(self, obs_dim: int = 12, action_dim: int = 6) -> None:
        super().__init__()
        self.liquid_layer = LiquidPlasticSynapseLayer(
            in_features=obs_dim,
            out_features=32,
            tau=0.015,
            eta=0.08,
        )
        self.out_head = nn.Linear(32, action_dim)

    def compute_control(
        self,
        obs: np.ndarray,
        dt: float = 0.005,
    ) -> Tuple[np.ndarray, float]:
        observation = np.asarray(obs, dtype=np.float32)
        observation_tensor = torch.tensor(
            observation,
            dtype=torch.float32,
        ).unsqueeze(0)
        hidden = self.liquid_layer.forward_step(
            observation_tensor,
            dt=dt,
        )
        action = (
            torch.tanh(self.out_head(hidden))
            .squeeze(0)
            .detach()
            .numpy()
        )
        plasticity_energy = float(
            torch.norm(self.liquid_layer.synaptic_traces).item()
        )
        return action, plasticity_energy
