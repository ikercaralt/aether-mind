"""
AETHER-MIND AI System
Author: Iker Caralt Amaro
Architecture:
 - Symbolic Cortex: Custom BPE Tokenizer & LLaMA-style Micro-Transformer Core
 - Motor Cortex: Continuous 3D Robot Environment & PPO/GAE Actor-Critic Policy
"""

from .tokenizer import BPETokenizer
from .transformer_core import (
    ModelConfig,
    RMSNorm,
    RotaryEmbedding,
    CausalSelfAttention,
    SwiGLUFFN,
    TransformerBlock,
    AetherTransformer,
    generate_synthetic_engineering_corpus,
)
from .robot_env_3d import RobotArmEnv3D
from .ppo_trainer import (
    RunningMeanStd,
    ActorCritic6DOF,
    PPOTrainer,
)

__all__ = [
    "BPETokenizer",
    "ModelConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "CausalSelfAttention",
    "SwiGLUFFN",
    "TransformerBlock",
    "AetherTransformer",
    "generate_synthetic_engineering_corpus",
    "RobotArmEnv3D",
    "RunningMeanStd",
    "ActorCritic6DOF",
    "PPOTrainer",
]
