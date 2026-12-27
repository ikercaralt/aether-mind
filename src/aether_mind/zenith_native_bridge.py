"""
AETHER-MIND ZENITH KERNEL - By Iker Caralt Amaro
Cache-aligned telemetry ring buffer.
"""

from __future__ import annotations

import ctypes
import time
from typing import Optional, Tuple

import numpy as np


class CacheAlignedTelemetrySlot(ctypes.Structure):
    """Exactly 64-byte cache-aligned telemetry slot."""

    _align_ = 64
    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("q", ctypes.c_float * 6),
        ("q_dot", ctypes.c_float * 6),
        ("energy_joules", ctypes.c_float),
        ("safety_barrier_h", ctypes.c_float),
    ]


assert ctypes.sizeof(CacheAlignedTelemetrySlot) == 64


class LockFreeSpscRingBuffer:
    """Bounded single-producer/single-consumer telemetry ring."""

    def __init__(self, capacity: int = 1024) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.slots = (CacheAlignedTelemetrySlot * self.capacity)()
        self.head = ctypes.c_uint64(0)
        self.tail = ctypes.c_uint64(0)

    def write_telemetry(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        energy: float,
        cbf_h: float,
        flags: int = 0,
    ) -> bool:
        del flags
        q_array = np.asarray(q, dtype=np.float32)
        q_dot_array = np.asarray(q_dot, dtype=np.float32)
        if q_array.shape != (6,) or q_dot_array.shape != (6,):
            raise ValueError("q and q_dot must contain six values")

        head = self.head.value
        tail = self.tail.value
        if head - tail >= self.capacity:
            return False

        slot = self.slots[head % self.capacity]
        slot.timestamp_ns = time.perf_counter_ns()
        for index in range(6):
            slot.q[index] = float(q_array[index])
            slot.q_dot[index] = float(q_dot_array[index])
        slot.energy_joules = float(energy)
        slot.safety_barrier_h = float(cbf_h)
        self.head.value = head + 1
        return True

    def read_latest(
        self,
    ) -> Optional[
        Tuple[int, np.ndarray, np.ndarray, float, float]
    ]:
        head = self.head.value
        tail = self.tail.value
        if head == tail:
            return None

        slot = self.slots[(head - 1) % self.capacity]
        timestamp = int(slot.timestamp_ns)
        q = np.array([slot.q[index] for index in range(6)], dtype=np.float32)
        q_dot = np.array(
            [slot.q_dot[index] for index in range(6)],
            dtype=np.float32,
        )
        energy = float(slot.energy_joules)
        cbf_h = float(slot.safety_barrier_h)
        self.tail.value = head
        return timestamp, q, q_dot, energy, cbf_h
