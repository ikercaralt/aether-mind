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
from .dynamics_featherstone import RigidLinkDynamics, FeatherstoneDynamics6DOF
from .multimodal_vla import (
    PointCloudEncoder,
    SinusoidalPosEmb,
    DiffusionActionDenoiser1D,
    ActionDiffusionPolicy,
)
from .closed_loop_cad_fea import (
    MechanicalSpec,
    RedesignAuditRecord,
    AutonomousCadFeaOptimizationLoop,
)
from .realtime_bridge import (
    crc16_ccitt,
    SocketCanFrameEncoder,
    export_model_to_torchscript,
    benchmark_realtime_jitter,
)
from .zenith_symplectic import (
    NeuralHamiltonianManifold,
    Ruth4thOrderSymplecticIntegrator,
)
from .zenith_diff_cad_fea import (
    DifferentiableInvoluteToothFEA,
    DifferentiableCadOptimizer,
)
from .zenith_liquid_plasticity import (
    LiquidPlasticSynapseLayer,
    ContinuousAdaptiveMotorController,
)
from .zenith_safety_cbf import ControlBarrierFunctionQP
from .zenith_native_bridge import (
    CacheAlignedTelemetrySlot,
    LockFreeSpscRingBuffer,
)
from .polyglot_compiler import UniversalPolyglotEngine
from .document_learner import (
    DocumentChunk,
    DocumentParser,
    NeuralVectorIndex,
    ContinualDocumentLearner,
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
    "RigidLinkDynamics",
    "FeatherstoneDynamics6DOF",
    "PointCloudEncoder",
    "SinusoidalPosEmb",
    "DiffusionActionDenoiser1D",
    "ActionDiffusionPolicy",
    "MechanicalSpec",
    "RedesignAuditRecord",
    "AutonomousCadFeaOptimizationLoop",
    "crc16_ccitt",
    "SocketCanFrameEncoder",
    "export_model_to_torchscript",
    "benchmark_realtime_jitter",
    "NeuralHamiltonianManifold",
    "Ruth4thOrderSymplecticIntegrator",
    "DifferentiableInvoluteToothFEA",
    "DifferentiableCadOptimizer",
    "LiquidPlasticSynapseLayer",
    "ContinuousAdaptiveMotorController",
    "ControlBarrierFunctionQP",
    "CacheAlignedTelemetrySlot",
    "LockFreeSpscRingBuffer",
    "UniversalPolyglotEngine",
    "DocumentChunk",
    "DocumentParser",
    "NeuralVectorIndex",
    "ContinualDocumentLearner",
]
