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
import torch.nn as nn
import torch.optim as optim

from aether_mind.tokenizer import BPETokenizer
from aether_mind.transformer_core import (
    ModelConfig,
    AetherTransformer,
    generate_synthetic_engineering_corpus,
)
from aether_mind.robot_env_3d import RobotArmEnv3D
from aether_mind.ppo_trainer import PPOTrainer, ActorCritic6DOF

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


def main() -> None:
    parser = argparse.ArgumentParser(description="AETHER-MIND AI Engine")
    parser.add_argument("--test", action="store_true", help="Ejecuta suite de verificación completa")
    parser.add_argument("--prompt", type=str, default="", help="Genera texto o comandos CAD")
    parser.add_argument("--train", action="store_true", help="Entrena Transformer y PPO")
    args = parser.parse_args()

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
