# AETHER-MIND

Suite de inteligencia artificial para robótica, geometría 3D y programación.
Integra un córtex simbólico BPE/Transformer con un córtex motor PPO 6-DOF y
una interfaz científica PySide6/PyVista.

## Uso

```bash
./run.sh --test
```

Para ejecutar la verificación avanzada de dinámica, difusión VLA, CAD-FEA y
exportación RTOS:

```bash
./run.sh --sota-test
```

Para validar los núcleos matemáticos Zenith:

```bash
./run.sh --zenith-test
```

Para validar el motor políglota y la ingesta documental:

```bash
./run.sh --master-test
```

Sin argumentos, la aplicación abre la interfaz científica. La primera ejecución
crea o reutiliza `.venv`, instala las dependencias y genera:

- `models/tokenizer.json`
- `models/aether_cortex.pt`

Para entrenamiento explícito:

```bash
./run.sh --train
```

Para inferencia con un prompt:

```bash
./run.sh --prompt "CREATE_GEAR "
```

## Estructura

- `src/aether_mind/tokenizer.py`: tokenizador BPE.
- `src/aether_mind/transformer_core.py`: micro-Transformer LLaMA-style.
- `src/aether_mind/robot_env_3d.py`: entorno robótico 6-DOF y cinemática DH.
- `src/aether_mind/ppo_trainer.py`: política Actor-Critic y PPO con GAE.
- `src/aether_mind/dynamics_featherstone.py`: RNEA y dinámica directa RK4.
- `src/aether_mind/multimodal_vla.py`: política de difusión DDPM 1D para acciones.
- `src/aether_mind/closed_loop_cad_fea.py`: bucle de auto-corrección estructural CAD-FEA.
- `src/aether_mind/realtime_bridge.py`: TorchScript, CRC16 y métricas de tiempo real.
- `src/aether_mind/studio_ui.py`: interfaz 3D, entrenamiento asíncrono y despachador.

## Pack de ingeniería

El proyecto incluye módulos deterministas para control industrial, PLC IEC 61131-3,
electrotecnia, algoritmos digitales, matemática verificada y bus Modbus:

- `src/aether_mind/control_lab.py`: Routh-Hurwitz, márgenes de Bode, PID Tustin y LQR.
- `src/aether_mind/plc_iec61131.py`: TON, TOF, CTU, SR y compilación GRAFCET a ST.
- `src/aether_mind/electro_rebt.py`: RLC, corrección de factor de potencia y secciones REBT/IPC-2221.
- `src/aether_mind/digital_algo_lab.py`: Quine-McCluskey, VHDL y estimación Big-O.
- `src/aether_mind/math_verifier.py`: sistemas lineales, FFT/THD, HiGHS y SymPy.
- `src/aether_mind/fieldbus_sim.py`: Modbus TCP/RTU y CRC-16.
- `src/aether_mind/engineering_tools.py`: dispatcher de 14 herramientas para `AetherAgent`.

Verificación:

```bash
./run.sh --test
python verify_engineering_pack.py
```

## Chatbot y Master Studio

El estudio proporciona 6 pestañas: chat Qwen, CAD ISO 53, laboratorio de ingeniería,
reflexión de código, documentos/repositorio y robótica 6-DOF:

```bash
./run.sh
./run.sh --chat
python verify_ui_upgrade.py
```
- `src/aether_mind/code_judge.py`: juez automático con GCC/Clang, ASan/LSan y validación Python.
- `src/aether_mind/rlvr_grpo_trainer.py`: optimización RLVR con GRPO y penalización KL.
- `src/aether_mind/synthetic_pairs.py`: generación verificable de pares Python/C++20.
- `src/aether_mind/ast_context_pruner.py`: podado de contexto con AST y Tree-sitter.

## RLVR opcional

Instala las herramientas de verificación adicionales:

```bash
python3 -m pip install -r requirements_rlvr.txt
python3 verify_rlvr_suite.py
```

## Instalación de escritorio

Los datos editables se guardan en la ruta de usuario del sistema operativo; puedes
sobrescribirla con `AETHER_HOME`. Para crear los iconos y empaquetar la aplicación:

```bash
python scripts/make_app_icon.py
python -m pip install pyinstaller
pyinstaller --noconfirm --clean aether_mind.spec
```

La regresión unificada se ejecuta con `./run.sh --test` e incluye las suites de
ingeniería, UI, agente y escritorio.
