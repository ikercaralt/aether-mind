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
