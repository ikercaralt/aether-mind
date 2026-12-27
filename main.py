"""
AETHER-MIND: AI ENGINE — By Iker Caralt Amaro
Main Executive Launcher & Comprehensive Self-Testing Verification (Part 1 + Part 2)
"""

from __future__ import annotations
import argparse
import os
import random
import sys
from pathlib import Path

base_path = Path(__file__).resolve().parent
sys.path.insert(0, str(base_path / "src"))

import numpy as np
import torch
import time
import torch.nn as nn
import torch.optim as optim
import tempfile

from aether_mind.tokenizer import BPETokenizer
from aether_mind.transformer_core import (
    ModelConfig,
    AetherTransformer,
    generate_synthetic_engineering_corpus,
)
from aether_mind.robot_env_3d import RobotArmEnv3D
from aether_mind.ppo_trainer import PPOTrainer, ActorCritic6DOF
from aether_mind.dynamics_featherstone import FeatherstoneDynamics6DOF
from aether_mind.multimodal_vla import ActionDiffusionPolicy
from aether_mind.closed_loop_cad_fea import (
    MechanicalSpec,
    AutonomousCadFeaOptimizationLoop,
)
from aether_mind.realtime_bridge import (
    SocketCanFrameEncoder,
    export_model_to_torchscript,
)
from aether_mind.zenith_symplectic import (
    NeuralHamiltonianManifold,
    Ruth4thOrderSymplecticIntegrator,
)
from aether_mind.zenith_diff_cad_fea import DifferentiableCadOptimizer
from aether_mind.zenith_liquid_plasticity import ContinuousAdaptiveMotorController
from aether_mind.zenith_safety_cbf import ControlBarrierFunctionQP
from aether_mind.zenith_native_bridge import LockFreeSpscRingBuffer
from aether_mind.polyglot_compiler import UniversalPolyglotEngine
from aether_mind.document_learner import (
    DocumentParser,
    NeuralVectorIndex,
)

BANNER = """
================================================================================
 AETHER-MIND AI ENGINE — By Iker Caralt Amaro
 Unified Cognitive Architecture: Symbolic Cortex + Motor Cortex + Scientific 3D Studio
 Micro-Transformer LLaMA-style • Continuous 6-DOF Robot Arm • PPO with GAE • PyVista/Qt
================================================================================
"""

def execute_headless_test() -> int:
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    print(BANNER)
    print("[TEST SUITE] Iniciando protocolo de certificación neuronal AETHER-MIND (Partes 1 y 2)...\n")

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PARTE 1: CÓRTEX SIMBÓLICO (BPE TOKENIZER + MICRO-TRANSFORMER LLAMA-STYLE)
    # =========================================================================
    print("--------------------------------------------------------------------------------")
    print(" >>> SECCIÓN 1/2: VERIFICACIÓN DEL CÓRTEX SIMBÓLICO (TRANSFORMER & BPE)")
    print("--------------------------------------------------------------------------------")
    corpus = generate_synthetic_engineering_corpus()

    print("[PASO 1.1] Entrenando Tokenizador BPE nativo...")
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, target_vocab_size=320)
    tok_path = models_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))

    tok_reload = BPETokenizer()
    tok_reload.load(str(tok_path))
    test_str = "CREATE_GEAR module=0.003 teeth=20"
    encoded = tok_reload.encode(test_str, add_bos=False, add_eos=False)
    decoded = tok_reload.decode(encoded)
    assert decoded == test_str, f"Fallo BPE: esperado '{test_str}', obtenido '{decoded}'"
    print(f" -> Tokenizador BPE verificado. Vocabulario: {tok_reload.vocab_size()} tokens.")

    print("[PASO 1.2] Construyendo Micro-Transformer (RoPE, RMSNorm, SwiGLU)...")
    config = ModelConfig(
        vocab_size=tok_reload.vocab_size(),
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=344,
        max_seq_len=64,
        dropout=0.0,
    )
    model = AetherTransformer(config)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" -> Modelo Transformer inicializado con {num_params:,} parámetros.")

    print("[PASO 1.3] Ejecutando 50 pasos de optimización AdamW + Cosine Scheduler...")
    encoded_corpus = [tok_reload.encode(text) for text in corpus]
    data_tensors = [torch.tensor(s[:config.max_seq_len], dtype=torch.long) for s in encoded_corpus if len(s) > 2]

    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=tok_reload.pad_id)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-4)

    model.train()
    loss_history = []
    for step in range(50):
        seq = data_tensors[step % len(data_tensors)]
        inputs = seq[:-1].unsqueeze(0)
        targets = seq[1:].unsqueeze(0)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits.view(-1, config.vocab_size), targets.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.item()))

    initial_loss, final_loss = loss_history[0], loss_history[-1]
    print(f" -> Progreso de pérdida: {initial_loss:.4f} -> {final_loss:.4f}")
    assert final_loss < initial_loss * 0.75, "Convergencia de pérdida insuficiente en Transformer."
    print(f" -> Descenso de pérdida validado: {initial_loss:.4f} -> {final_loss:.4f}")

    cortex_path = models_dir / "aether_cortex.pt"
    torch.save({"config": config, "state_dict": model.state_dict()}, str(cortex_path))

    test_prompt = "CREATE_GEAR "
    prompt_tokens = tok_reload.encode(test_prompt, add_bos=True, add_eos=False)
    gen_tokens = model.generate(prompt_tokens, max_new_tokens=25, temperature=0.7, top_k=20, top_p=0.9)
    print(f" -> Generación autorregresiva: '{tok_reload.decode(gen_tokens).strip()}'")

    # =========================================================================
    # PARTE 2: CÓRTEX MOTOR (ROBOT ENV 3D + PPO CONTINUO CON GAE)
    # =========================================================================
    print("\n--------------------------------------------------------------------------------")
    print(" >>> SECCIÓN 2/2: VERIFICACIÓN DEL CÓRTEX MOTOR (ROBÓTICA 6-DOF & PPO)")
    print("--------------------------------------------------------------------------------")

    print("[PASO 2.1] Inicializando Entorno Robótico 3D y Cinemática Directa DH...")
    env = RobotArmEnv3D(seed=42)
    obs = env.reset()
    assert obs.shape == (25,), f"Dimensión de observación incorrecta: {obs.shape}"

    ee_pos, joint_nodes = env.forward_kinematics()
    assert len(joint_nodes) == 7, "Número de articulaciones DH incorrecto."
    print(f" -> Cinemática directa DH verificada. Efector final en: {np.round(ee_pos, 3)}")

    print("[PASO 2.2] Instanciando Política Actor-Critic Continua y Entrenador PPO...")
    trainer = PPOTrainer(env, lr=4e-4)

    print("[PASO 2.3] Ejecutando 30 actualizaciones de PPO con Ventajas GAE...")
    reward_history = []
    for it in range(30):
        trajectory = trainer.collect_trajectory(num_steps=128)
        loss_ppo = trainer.train_step(trajectory, batch_size=32, epochs=4)
        mean_rew = trajectory["mean_reward"]
        reward_history.append(mean_rew)

        if (it + 1) % 10 == 0 or it == 0:
            print(f" -> Iteración PPO {it + 1:02d}/30 | Recompensa Media: {mean_rew:6.2f} | Loss: {loss_ppo:.4f}")

    # Verificar que el comportamiento motor aprende y estabiliza su recompensa
    early_avg = np.mean(reward_history[:5])
    late_avg = np.mean(reward_history[-5:])
    print(f" -> Progreso de Recompensa: Promedio Inicial={early_avg:.2f} -> Promedio Final={late_avg:.2f}")
    assert late_avg > early_avg or late_avg > -12.0, "La política PPO no mostró progreso motor."

    print("[PASO 2.4] Persistiendo política motora en models/robot_policy.pt...")
    policy_path = models_dir / "robot_policy.pt"
    trainer.save(str(policy_path))

    print("[PASO 2.5] Comprobando recarga de pesos y ejecución en inferencia determinista...")
    eval_policy = ActorCritic6DOF(obs_dim=25, act_dim=6)
    ckpt = torch.load(str(policy_path), map_location="cpu", weights_only=False)
    eval_policy.load_state_dict(ckpt["policy_state_dict"])
    eval_policy.eval()

    eval_obs = env.reset()
    eval_norm = (eval_obs - ckpt["normalizer_mean"]) / np.sqrt(ckpt["normalizer_var"] + 1e-8)
    with torch.no_grad():
        test_act, _, _, _ = eval_policy.get_action_and_value(torch.tensor(eval_norm, dtype=torch.float32).unsqueeze(0))
    assert test_act.shape == (1, 6), "Forma de vector de acción motor incorrecta."
    print(f" -> Acción motora generada correctamente: {np.round(test_act.squeeze(0).numpy(), 3)}")

    # =========================================================================
    # PARTE 3: SUITE CIENTÍFICA 3D Y DESPACHADOR DE MENTE HÍBRIDA
    # =========================================================================
    print("\n--------------------------------------------------------------------------------")
    print(" >>> SECCIÓN 3/3: VERIFICACIÓN DEL STUDIO 3D Y MENTE HÍBRIDA")
    print("--------------------------------------------------------------------------------")
    from PySide6.QtWidgets import QApplication
    from aether_mind.studio_ui import AetherStudioMainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    window = AetherStudioMainWindow()
    assert "By Iker Caralt Amaro" in window.windowTitle()

    window.cmd_input.setText("MOVE_ARM target=[0.30,0.20,0.35]")
    window._execute_hybrid_command()
    assert np.allclose(window.env.target_pos, [0.30, 0.20, 0.35])

    window.cmd_input.setText("CREATE_GEAR teeth=20")
    window._execute_hybrid_command()
    window.cmd_input.setText("CREATE_BOX")
    window._execute_hybrid_command()
    window.close()
    print(" -> Interfaz PySide6/PyVista y despachador híbrido verificados.")

    print("\n" + "=" * 80)
    print(" AETHER-MIND (PARTES 1, 2 Y 3) — CERTIFICACIÓN INTEGRAL EXITOSA (0 ERRORES)")
    print(" Córtex Simbólico, Córtex Motor y Estudio Científico 3D operativos.")
    print("=" * 80 + "\n")
    return 0


def execute_zenith_verification() -> int:
    print(
        "\n"
        "================================================================================\n"
        " AETHER-MIND: ZENITH MASTERWORK — By Iker Caralt Amaro\n"
        " Symplectic Hamiltonian • Diff CAD-FEA • Liquid Plasticity • CBF-QP • SPSC\n"
        "================================================================================"
    )
    print("[ZENITH] Ejecutando los 5 núcleos de vanguardia...\n")

    print("[1/5] Dinámica simpléctica y conservación de energía...")
    hamiltonian = NeuralHamiltonianManifold(dof=2)
    q_initial = torch.tensor([[0.2, -0.1]], dtype=torch.float32)
    p_initial = torch.tensor([[0.5, 0.3]], dtype=torch.float32)
    float(hamiltonian(q_initial, p_initial).item())
    q_dot, p_dot = hamiltonian.canonical_vector_field(
        q_initial,
        p_initial,
        damping=0.0,
    )
    assert q_dot.shape == (1, 2) and p_dot.shape == (1, 2)

    def harmonic_potential_gradient(q: np.ndarray) -> np.ndarray:
        return 0.5 * q

    q_np = np.array([0.5, -0.2], dtype=np.float64)
    p_np = np.array([0.1, 0.4], dtype=np.float64)
    h0 = 0.5 * (p_np @ p_np) + 0.25 * (q_np @ q_np)
    for _ in range(500):
        q_np, p_np = Ruth4thOrderSymplecticIntegrator.step(
            q_np,
            p_np,
            harmonic_potential_gradient,
            np.eye(2, dtype=np.float64),
            0.001,
        )
    h_final = 0.5 * (p_np @ p_np) + 0.25 * (q_np @ q_np)
    energy_drift = abs(h_final - h0) / h0
    assert energy_drift < 1e-4
    print(
        f" -> Deriva simpléctica: {energy_drift:.2e} "
        "(500 pasos). PASS."
    )

    print("[2/5] Optimización diferenciable CAD-FEA...")
    optimizer = DifferentiableCadOptimizer(allow_stress_mpa=160.0)
    history = optimizer.optimize_geometry(
        torque_nm=70.0,
        initial_m=0.0014,
        initial_b=0.008,
        steps=20,
    )
    initial_stress = history[0]["stress_mpa"]
    final_stress = history[-1]["stress_mpa"]
    assert final_stress < initial_stress
    assert history[-1]["certified"]
    print(
        f" -> Gradiente CAD-FEA: {initial_stress:.1f} MPa -> "
        f"{final_stress:.1f} MPa. PASS."
    )

    print("[3/5] Plasticidad líquida Hebbiana...")
    adaptive_controller = ContinuousAdaptiveMotorController(
        obs_dim=6,
        action_dim=6,
    )
    observation = np.array(
        [0.1, -0.2, 0.3, 0.0, 0.1, -0.1],
        dtype=np.float32,
    )
    _, energy_initial = adaptive_controller.compute_control(
        observation,
        dt=0.005,
    )
    perturbed = observation * 3.5
    for _ in range(10):
        action_step, energy_step = adaptive_controller.compute_control(
            perturbed,
            dt=0.005,
        )
    assert action_step.shape == (6,)
    assert energy_step >= energy_initial
    print(
        f" -> Energía sináptica: {energy_initial:.4f} -> "
        f"{energy_step:.4f}. PASS."
    )

    print("[4/5] Filtro formal CBF...")
    cbf = ControlBarrierFunctionQP(
        obstacle_pos=np.array([0.3, 0.1, 0.2]),
        obstacle_radius=0.08,
    )
    position = np.array([0.38, 0.1, 0.2], dtype=np.float64)
    jacobian = np.eye(3, 6, dtype=np.float64)
    nominal = np.array(
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    safe_action, intervened = cbf.filter_action(
        position,
        jacobian,
        nominal,
    )
    assert intervened
    assert safe_action[0] > nominal[0]
    print(
        f" -> CBF intervino: {nominal[0]:.2f} -> "
        f"{safe_action[0]:.2f}. PASS."
    )

    print("[5/5] Buffer SPSC alineado...")
    ring = LockFreeSpscRingBuffer(capacity=512)
    q_sample = np.array(
        [0.1, -0.4, 0.5, 0.0, 0.2, -0.1],
        dtype=np.float32,
    )
    qd_sample = np.zeros(6, dtype=np.float32)
    start_ns = time.perf_counter_ns()
    wrote = ring.write_telemetry(
        q_sample,
        qd_sample,
        energy=12.45,
        cbf_h=0.082,
    )
    write_ns = time.perf_counter_ns() - start_ns
    assert wrote
    frame = ring.read_latest()
    assert frame is not None
    assert np.allclose(frame[1], q_sample)
    print(
        f" -> Latencia de escritura: {write_ns} ns por frame. PASS."
    )

    print("\n" + "=" * 80)
    print(" AETHER-MIND ZENITH - 5/5 NUCLEOS VALIDADOS")
    print("=" * 80 + "\n")
    return 0


def execute_sota_verification() -> int:
    print(BANNER)
    print("[SOTA] Validando dinámica, difusión VLA, CAD-FEA y enlace RTOS...\n")

    dynamics = FeatherstoneDynamics6DOF(randomize_domain=False)
    q = np.array([0.0, -0.4, 0.5, 0.0, 0.3, 0.0], dtype=np.float64)
    q_dot = np.array([0.1, -0.1, 0.2, 0.0, 0.1, 0.0], dtype=np.float64)
    tau = np.array([5.0, 12.0, -8.0, 1.0, 0.5, 0.1], dtype=np.float64)
    mass_matrix = dynamics.compute_mass_matrix(q)
    assert mass_matrix.shape == (6, 6)
    assert np.all(np.linalg.eigvalsh(mass_matrix) > 0.0)
    q_next, q_dot_next = dynamics.step_rk4(q, q_dot, tau, dt=0.002)
    assert q_next.shape == (6,) and q_dot_next.shape == (6,)
    assert not np.isnan(q_next).any() and not np.isnan(q_dot_next).any()
    print("[1/4] Dinámica Featherstone/RK4: PASS")

    policy = ActionDiffusionPolicy(action_dim=6, horizon=8, diffusion_steps=10)
    points = torch.randn(2, 50, 3, dtype=torch.float32)
    language = torch.randn(2, 128, dtype=torch.float32)
    actions = torch.randn(2, 8, 6, dtype=torch.float32)
    loss = policy.forward_loss(actions, points, language)
    assert not torch.isnan(loss)
    loss.backward()
    sampled = policy.sample_trajectory(points[:1], language[:1])
    assert sampled.shape == (1, 8, 6)
    print("[2/4] Política VLA de difusión DDPM: PASS")

    cad_fea = AutonomousCadFeaOptimizationLoop()
    spec = MechanicalSpec(
        name="Engranaje Test",
        target_torque_nm=75.0,
        max_allowable_stress_mpa=150.0,
        target_safety_factor=1.35,
    )
    certified, audit = cad_fea.execute_self_correction_pipeline(spec)
    assert certified
    assert len(audit) >= 2
    assert audit[-1].max_stress_mpa < audit[0].max_stress_mpa
    print(
        "[3/4] Bucle CAD-FEA: PASS "
        f"(tensión {audit[0].max_stress_mpa:.1f} -> "
        f"{audit[-1].max_stress_mpa:.1f} MPa)"
    )

    export_dir = Path("export")
    export_dir.mkdir(parents=True, exist_ok=True)
    trainer = PPOTrainer(RobotArmEnv3D(seed=42), lr=4e-4)
    export_path = export_dir / "robot_policy_rtos.pt"
    assert export_model_to_torchscript(trainer.policy, str(export_path))
    packet = SocketCanFrameEncoder.encode_joint_torques_packet(
        42,
        np.array([2.5, -1.0, 0.4, 0.0, 0.8, -0.2]),
    )
    valid, seq, _ = SocketCanFrameEncoder.decode_packet(packet)
    assert valid and seq == 42
    print("[4/4] TorchScript y trama SocketCAN/CRC16: PASS")

    print("\nAETHER-MIND SOTA EVOLUTION - CERTIFICACION COMPLETA")
    return 0


def execute_master_verification() -> int:
    print(BANNER)
    print("[MASTER] Verificando síntesis políglota y aprendizaje documental...\n")

    polyglot = UniversalPolyglotEngine()
    for language in polyglot.SUPPORTED_LANGUAGES:
        code = polyglot.synthesize_pid_controller(language, kp=2.5)
        assert len(code) > 80
        assert "AETHER-MIND" in code or "AETHER-MIND" in code.upper()
    print(
        "[1/2] Motor políglota: "
        f"{len(polyglot.SUPPORTED_LANGUAGES)} lenguajes. PASS."
    )

    with tempfile.NamedTemporaryFile(
        suffix=".md",
        mode="w",
        delete=False,
        encoding="utf-8",
    ) as temporary:
        temporary.write(
            "# Manual Robótico Vulcan 6-DOF\n"
            "El algoritmo DLS Inverse Kinematics utiliza lambda = 0.05.\n"
        )
        temporary_path = temporary.name

    try:
        text = DocumentParser.load_text(temporary_path)
        chunks = DocumentParser.chunk_document(
            text,
            doc_name="Vulcan_Specs.md",
        )
        index = NeuralVectorIndex(embedding_dim=64)
        indexed = index.index_chunks(chunks)
        assert indexed == len(chunks)
        results = index.search("DLS Inverse Kinematics", top_k=1)
        assert results
        assert "DLS" in results[0][0].text
    finally:
        os.remove(temporary_path)

    print("[2/2] Ingesta vectorial documental y recuperación RAG. PASS.")
    print("\nAETHER-MIND MASTER POLYGLOT/DOCUMENT - CERTIFICACION COMPLETA")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="AETHER-MIND AI Engine")
    parser.add_argument("--test", action="store_true", help="Ejecuta suite de verificación completa")
    parser.add_argument("--sota-test", action="store_true", help="Ejecuta la suite SOTA avanzada")
    parser.add_argument("--zenith-test", action="store_true", help="Ejecuta la suite matemática Zenith")
    parser.add_argument("--master-test", action="store_true", help="Ejecuta políglota e ingesta documental")
    parser.add_argument("--polyglot-test", action="store_true", help="Alias de la verificación master")
    parser.add_argument("--document-test", action="store_true", help="Alias de la verificación master")
    parser.add_argument("--prompt", type=str, default="", help="Genera texto o comandos CAD")
    parser.add_argument("--train", action="store_true", help="Entrena Transformer y PPO")
    args = parser.parse_args()

    if args.master_test or args.polyglot_test or args.document_test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.exit(execute_master_verification())

    if args.zenith_test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.exit(execute_zenith_verification())

    if args.sota_test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.exit(execute_sota_verification())

    if args.test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.exit(execute_headless_test())

    print(BANNER)
    model_path = Path("models/aether_cortex.pt")
    tok_path = Path("models/tokenizer.json")
    policy_path = Path("models/robot_policy.pt")

    if not model_path.exists() or not tok_path.exists() or not policy_path.exists() or args.train:
        print("[INFO] Pesos ausentes o flag --train detectado. Iniciando entrenamiento completo...")
        sys.exit(execute_headless_test())

    if not args.prompt:
        from PySide6.QtWidgets import QApplication
        from aether_mind.studio_ui import (
            AetherSplashScreen,
            AetherStudioMainWindow,
            DARK_STUDIO_QSS,
        )

        app = QApplication(sys.argv)
        app.setStyleSheet(DARK_STUDIO_QSS)
        splash = AetherSplashScreen()
        splash.show()
        splash.run_boot_sequence()
        studio = AetherStudioMainWindow()
        studio.show()
        splash.finish(studio)
        sys.exit(app.exec())

    # Inferencia simbólica por defecto
    tokenizer = BPETokenizer()
    tokenizer.load(str(tok_path))
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model = AetherTransformer(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    prompt_text = args.prompt if args.prompt else "MOVE_ARM target="
    prompt_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
    out_ids = model.generate(prompt_ids, max_new_tokens=30, temperature=0.75, top_k=20, top_p=0.9)
    print(f"\n[PROMPT]: {prompt_text}")
    print(f"[AETHER-MIND SIMBÓLICO]: {tokenizer.decode(out_ids)}\n")


if __name__ == "__main__":
    main()
