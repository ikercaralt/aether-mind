"""
AETHER-MIND AI ENGINE - By Iker Caralt Amaro
Module: Real-time export and SocketCAN frame helpers.
"""

from __future__ import annotations

import logging
import struct
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

LOGGER = logging.getLogger(__name__)


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class SocketCanFrameEncoder:
    HEADER = b"\xAA\x55"

    @classmethod
    def encode_joint_torques_packet(cls, seq: int, torques_nm: np.ndarray) -> bytes:
        torques = np.asarray(torques_nm, dtype=np.float32)
        if torques.shape != (6,) or not np.all(np.isfinite(torques)):
            raise ValueError("A 6-DOF torque vector with finite values is required")
        payload = struct.pack("<I6f", seq, *torques)
        checksum = crc16_ccitt(cls.HEADER + payload)
        return cls.HEADER + payload + struct.pack("<H", checksum)

    @classmethod
    def decode_packet(cls, packet: bytes) -> Tuple[bool, int, np.ndarray]:
        if len(packet) != 32 or not packet.startswith(cls.HEADER):
            return False, 0, np.zeros(6, dtype=np.float32)
        payload = packet[2:30]
        received_checksum = struct.unpack("<H", packet[30:32])[0]
        if crc16_ccitt(packet[:30]) != received_checksum:
            return False, 0, np.zeros(6, dtype=np.float32)
        seq = struct.unpack("<I", payload[:4])[0]
        torques = np.array(struct.unpack("<6f", payload[4:28]), dtype=np.float32)
        return True, seq, torques


def export_model_to_torchscript(
    policy_module: nn.Module,
    export_path: str,
) -> bool:
    """Compile the policy actor to a TorchScript artifact."""
    policy_module.eval()
    if not hasattr(policy_module, "actor"):
        LOGGER.error("Policy module does not expose an actor submodule")
        return False

    dummy_obs = torch.randn(1, 25, dtype=torch.float32)
    try:
        if hasattr(torch.jit, "trace"):
            traced_model = torch.jit.trace(policy_module.actor, dummy_obs)
        elif hasattr(torch.jit, "script"):
            traced_model = torch.jit.script(policy_module.actor)
        else:
            destination = Path(export_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "format": "torch-state-dict",
                    "model_state_dict": policy_module.actor.state_dict(),
                },
                str(destination),
            )
            LOGGER.warning(
                "Torch JIT is unavailable; saved an actor state-dict snapshot"
            )
            return True
        destination = Path(export_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        traced_model.save(str(destination))
        return True
    except (RuntimeError, ValueError, OSError, AttributeError, TypeError) as error:
        LOGGER.exception("TorchScript export failed: %s", error)
        return False


def benchmark_realtime_jitter(
    iterations: int = 1000,
    target_hz: float = 1000.0,
) -> Tuple[float, float]:
    if iterations <= 0 or target_hz <= 0.0:
        raise ValueError("iterations and target_hz must be positive")
    target_dt_ns = int((1.0 / target_hz) * 1e9)
    delays_us: list[float] = []
    t_start = time.perf_counter_ns()
    next_deadline = t_start + target_dt_ns

    for _ in range(iterations):
        _ = np.sin(np.random.rand(6))
        now = time.perf_counter_ns()
        error_us = (now - next_deadline) / 1000.0
        delays_us.append(abs(error_us))
        next_deadline += target_dt_ns
        while time.perf_counter_ns() < next_deadline:
            pass

    return float(np.mean(delays_us)), float(np.max(delays_us))
