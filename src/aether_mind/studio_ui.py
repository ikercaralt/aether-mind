"""
AETHER-MIND AI ENGINE - By Iker Caralt Amaro
Scientific 3D desktop suite with live training threads and hybrid command dispatch.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyvista as pv
import torch
import torch.nn as nn
import torch.optim as optim
from pyvistaqt import QtInteractor
from PySide6.QtCore import QCoreApplication, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWidgets import QApplication, QSplashScreen

from .ppo_trainer import ActorCritic6DOF, PPOTrainer
from .robot_env_3d import RobotArmEnv3D
from .tokenizer import BPETokenizer
from .transformer_core import (
    AetherTransformer,
    ModelConfig,
    generate_synthetic_engineering_corpus,
)
from .multimodal_vla import ActionDiffusionPolicy
from .closed_loop_cad_fea import (
    MechanicalSpec,
    AutonomousCadFeaOptimizationLoop,
)
from .realtime_bridge import (
    export_model_to_torchscript,
    SocketCanFrameEncoder,
)
from .polyglot_compiler import UniversalPolyglotEngine
from .document_learner import (
    DocumentParser,
    NeuralVectorIndex,
    ContinualDocumentLearner,
)


DARK_STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0d0f12;
    color: #e6edf3;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QFrame#panelFrame {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
}
QGroupBox {
    font-weight: 700;
    color: #58a6ff;
    border: 1px solid #30363d;
    border-radius: 6px;
    margin-top: 14px;
    padding-top: 14px;
}
QPushButton {
    background-color: #21262d;
    border: 1px solid #363b42;
    border-radius: 4px;
    padding: 6px 12px;
    color: #c9d1d9;
}
QPushButton:hover { border-color: #58a6ff; color: #ffffff; }
QPushButton#actionButtonPrimary {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}
QLineEdit, QTextEdit {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 4px 8px;
    color: #f0f6fc;
}
QProgressBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    text-align: center;
}
QStatusBar {
    background-color: #161b22;
    color: #8b949e;
    border-top: 1px solid #30363d;
}
"""


class RLLiveTrainerWorker(QThread):
    iteration_step = Signal(int, float, float, float)
    pose_update = Signal(object, object, object)
    activations_update = Signal(dict)
    finished_training = Signal(str)

    def __init__(self, trainer: PPOTrainer, total_iterations: int = 40) -> None:
        super().__init__()
        self.trainer = trainer
        self.total_iterations = total_iterations
        self.running = True

    def run(self) -> None:
        for iteration in range(self.total_iterations):
            if not self.running:
                break
            trajectory = self.trainer.collect_trajectory(num_steps=128)
            loss = self.trainer.train_step(trajectory, batch_size=32, epochs=4)
            ee_pos, joint_nodes = self.trainer.env.forward_kinematics()
            distance = float(np.linalg.norm(self.trainer.env.target_pos - ee_pos))

            normalized = self.trainer.obs_normalizer.normalize(self.trainer.env._get_obs())
            observation = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action, _, _, value = self.trainer.policy.get_action_and_value(observation)

            stats = {
                "l1_norm": float(torch.norm(self.trainer.policy.actor[0].weight).item()),
                "l2_norm": float(torch.norm(self.trainer.policy.actor[2].weight).item()),
                "mu": action.squeeze(0).numpy().tolist(),
                "val": float(value.item()),
            }
            self.iteration_step.emit(iteration + 1, trajectory["mean_reward"], loss, distance)
            self.pose_update.emit(ee_pos, joint_nodes, self.trainer.env.target_pos.copy())
            self.activations_update.emit(stats)
            time.sleep(0.01)
        self.finished_training.emit("Entrenamiento PPO finalizado con exito.")

    def stop(self) -> None:
        self.running = False
        self.wait()


class DemonstrationWorker(QThread):
    pose_step = Signal(object, object, object)
    episode_done = Signal(float, bool)

    def __init__(
        self,
        env: RobotArmEnv3D,
        policy: ActorCritic6DOF,
        normalizer,
    ) -> None:
        super().__init__()
        self.env = env
        self.policy = policy
        self.normalizer = normalizer
        self.running = True

    def run(self) -> None:
        observation = self.env.reset()
        total_reward = 0.0
        for _ in range(self.env.max_steps):
            if not self.running:
                break
            normalized = self.normalizer.normalize(observation)
            tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _ = self.policy.get_action_and_value(tensor)
            observation, reward, done, info = self.env.step(action.squeeze(0).numpy())
            total_reward += reward
            ee_pos, joint_nodes = self.env.forward_kinematics()
            self.pose_step.emit(ee_pos, joint_nodes, self.env.target_pos.copy())
            time.sleep(0.035)
            if done:
                self.episode_done.emit(total_reward, bool(info.get("reached", 0.0)))
                return
        self.episode_done.emit(total_reward, False)

    def stop(self) -> None:
        self.running = False
        self.wait()


class TransformerLiveTrainerWorker(QThread):
    step_progress = Signal(int, float)
    finished_training = Signal(str)

    def __init__(
        self,
        model: AetherTransformer,
        tokenizer: BPETokenizer,
        corpus: List[str],
        steps: int = 35,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.corpus = corpus
        self.steps = steps
        self.running = True

    def run(self) -> None:
        optimizer = optim.AdamW(self.model.parameters(), lr=2.5e-3, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_id)
        tensors = [
            torch.tensor(sequence[:64], dtype=torch.long)
            for text in self.corpus
            if len(sequence := self.tokenizer.encode(text)) > 2
        ]

        self.model.train()
        for step in range(self.steps):
            if not self.running:
                break
            sequence = tensors[step % len(tensors)]
            inputs = sequence[:-1].unsqueeze(0)
            targets = sequence[1:].unsqueeze(0)
            optimizer.zero_grad()
            logits = self.model(inputs)
            loss = criterion(logits.view(-1, self.model.config.vocab_size), targets.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            self.step_progress.emit(step + 1, float(loss.item()))
            time.sleep(0.02)
        self.finished_training.emit("Entrenamiento del Transformer completado.")

    def stop(self) -> None:
        self.running = False
        self.wait()


class AetherSplashScreen(QSplashScreen):
    def __init__(self) -> None:
        pixmap = QPixmap(580, 340)
        pixmap.fill(QColor("#0e1013"))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor("#30363d"))
        painter.drawRect(0, 0, 579, 339)
        painter.setPen(QColor("#58a6ff"))
        painter.setFont(QFont("Segoe UI", 20, QFont.Bold))
        painter.drawText(40, 75, "AETHER-MIND AI ENGINE")
        painter.setPen(QColor("#f0f6fc"))
        painter.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        painter.drawText(40, 108, "By Iker Caralt Amaro")
        painter.setPen(QColor("#8b949e"))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(40, 138, "Robotics, 3D CAD & Neural Programming")
        painter.end()
        super().__init__(pixmap, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setGeometry(40, 260, 500, 6)
        self.progress_bar.setTextVisible(False)
        self.status_label = QLabel("Cargando tensores neuronales...", self)
        self.status_label.setGeometry(40, 235, 500, 20)

    def run_boot_sequence(self) -> None:
        stages = [
            ("Iniciando Cortex Simbolico...", 20),
            ("Inicializando cinematica 6-DOF...", 50),
            ("Conectando visor VTK/PyVista...", 75),
            ("Sincronizando mente hibrida...", 90),
            ("AETHER-MIND listo.", 100),
        ]
        for message, progress in stages:
            self.status_label.setText(message)
            self.progress_bar.setValue(progress)
            QCoreApplication.processEvents()
            time.sleep(0.25)


class AetherStudioMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            "AETHER-MIND: IA Autónoma de Robótica, 3D y Programación — By Iker Caralt Amaro"
        )
        self.resize(1440, 920)

        self.env = RobotArmEnv3D(seed=42)
        self.trainer = PPOTrainer(self.env, lr=4e-4)
        self.polyglot = UniversalPolyglotEngine()
        self.doc_index = NeuralVectorIndex(embedding_dim=64)
        self.curr_doc_text: Optional[str] = None
        self.vla_policy = ActionDiffusionPolicy(
            action_dim=6,
            horizon=8,
            diffusion_steps=15,
        )
        self.cad_fea_loop = AutonomousCadFeaOptimizationLoop()
        self.corpus = generate_synthetic_engineering_corpus()
        self.tokenizer = BPETokenizer()
        tokenizer_file = Path("models/tokenizer.json")
        if tokenizer_file.exists():
            self.tokenizer.load(str(tokenizer_file))
        else:
            self.tokenizer.train(self.corpus, target_vocab_size=320)
            self.tokenizer.save(str(tokenizer_file))

        config = ModelConfig(
            vocab_size=self.tokenizer.vocab_size(),
            d_model=128,
            n_heads=4,
            n_layers=3,
            d_ff=344,
            max_seq_len=64,
        )
        self.transformer = AetherTransformer(config)
        cortex_file = Path("models/aether_cortex.pt")
        if cortex_file.exists():
            checkpoint = torch.load(str(cortex_file), map_location="cpu", weights_only=False)
            self.transformer.load_state_dict(checkpoint["state_dict"])

        policy_file = Path("models/robot_policy.pt")
        if policy_file.exists():
            self.trainer.load(str(policy_file))
        self.doc_learner = ContinualDocumentLearner(
            self.transformer,
            self.tokenizer,
        )

        self.rl_worker: Optional[RLLiveTrainerWorker] = None
        self.demo_worker: Optional[DemonstrationWorker] = None
        self.tf_worker: Optional[TransformerLiveTrainerWorker] = None

        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)
        self._build_rl_tab()
        self._build_hybrid_tab()
        self._build_inspector_tab()
        self._build_sota_tab()
        self._build_polyglot_tab()
        self._build_document_tab()

        self.status = QStatusBar(self)
        self.setStatusBar(self.status)
        self.status.showMessage(
            "AETHER-MIND — By Iker Caralt Amaro | Mente Híbrida y Córtex Operativos"
        )

    def _draw_metric_grid(self, plotter: QtInteractor) -> None:
        grid = pv.Plane(
            center=(0.0, 0.0, -0.001),
            direction=(0.0, 0.0, 1.0),
            i_size=0.6,
            j_size=0.6,
            i_resolution=20,
            j_resolution=20,
        )
        plotter.add_mesh(
            grid,
            style="wireframe",
            color="#21262d",
            opacity=0.4,
            name="_grid",
        )

    def _render_arm_state(
        self,
        ee_pos: np.ndarray,
        joint_nodes: List[np.ndarray],
        target_pos: np.ndarray,
    ) -> None:
        del ee_pos
        for index in range(len(joint_nodes) - 1):
            start = joint_nodes[index]
            end = joint_nodes[index + 1]
            vector = end - start
            length = float(np.linalg.norm(vector))
            if length > 1e-4:
                cylinder = pv.Cylinder(
                    center=0.5 * (start + end),
                    direction=vector,
                    radius=0.024 - index * 0.002,
                    height=length,
                )
                self.rl_plotter.add_mesh(
                    cylinder,
                    color="#58a6ff",
                    smooth_shading=True,
                    name=f"link_{index}",
                )
            joint = pv.Sphere(radius=0.028, center=start)
            self.rl_plotter.add_mesh(joint, color="#1f6feb", name=f"joint_{index}")

        target = pv.Sphere(radius=0.03, center=target_pos)
        self.rl_plotter.add_mesh(target, color="#2ea043", smooth_shading=True, name="_target")
        obstacle = pv.Sphere(
            radius=self.env.obstacle_radius,
            center=self.env.obstacle_center,
        )
        self.rl_plotter.add_mesh(
            obstacle,
            color="#f85149",
            opacity=0.65,
            name="_obstacle",
        )
        self.rl_plotter.render()

    def _build_rl_tab(self) -> None:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        splitter = QSplitter(Qt.Horizontal)

        self.rl_plotter = QtInteractor(tab)
        self.rl_plotter.set_background("#0d0f12")
        self.rl_plotter.enable_3_lights()
        self.rl_plotter.add_axes()
        self._draw_metric_grid(self.rl_plotter)
        splitter.addWidget(self.rl_plotter.interactor)

        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)
        controls = QGroupBox("CONTROL PPO")
        control_layout = QVBoxLayout(controls)

        self.btn_train_rl = QPushButton("Entrenar IA en Vivo")
        self.btn_train_rl.setObjectName("actionButtonPrimary")
        self.btn_train_rl.clicked.connect(self._toggle_rl_training)
        control_layout.addWidget(self.btn_train_rl)

        self.btn_demo_rl = QPushButton("Demostrar Politica Entrenada")
        self.btn_demo_rl.clicked.connect(self._start_demo)
        control_layout.addWidget(self.btn_demo_rl)

        self.rl_progress = QProgressBar()
        self.rl_progress.setRange(0, 40)
        control_layout.addWidget(self.rl_progress)
        panel_layout.addWidget(controls)

        metrics = QGroupBox("TELEMETRIA MOTORA")
        self.lbl_rl_iter = QLabel("0 / 40")
        self.lbl_rl_reward = QLabel("-")
        self.lbl_rl_loss = QLabel("-")
        self.lbl_rl_dist = QLabel("-")
        metric_layout = QVBoxLayout(metrics)
        metric_layout.addWidget(QLabel("Iteracion:"))
        metric_layout.addWidget(self.lbl_rl_iter)
        metric_layout.addWidget(QLabel("Recompensa media:"))
        metric_layout.addWidget(self.lbl_rl_reward)
        metric_layout.addWidget(QLabel("Pérdida PPO:"))
        metric_layout.addWidget(self.lbl_rl_loss)
        metric_layout.addWidget(QLabel("Distancia al objetivo:"))
        metric_layout.addWidget(self.lbl_rl_dist)
        panel_layout.addWidget(metrics)
        panel_layout.addStretch()

        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 72)
        splitter.setStretchFactor(1, 28)
        layout.addWidget(splitter)
        self.tabs.addTab(tab, "Gimnasio 3D PPO")
        self._render_arm_state(*self.env.forward_kinematics(), self.env.target_pos)

    def _toggle_rl_training(self) -> None:
        if self.rl_worker and self.rl_worker.isRunning():
            self.rl_worker.stop()
            self.rl_worker = None
            self.btn_train_rl.setText("Entrenar IA en Vivo")
            return
        self.btn_train_rl.setText("Detener Entrenamiento")
        self.rl_worker = RLLiveTrainerWorker(self.trainer)
        self.rl_worker.iteration_step.connect(self._on_rl_iteration)
        self.rl_worker.pose_update.connect(self._render_arm_state)
        self.rl_worker.activations_update.connect(self._on_activations_update)
        self.rl_worker.finished_training.connect(self._on_rl_finished)
        self.rl_worker.start()

    def _on_rl_iteration(
        self,
        iteration: int,
        reward: float,
        loss: float,
        distance: float,
    ) -> None:
        self.rl_progress.setValue(iteration)
        self.lbl_rl_iter.setText(f"{iteration} / 40")
        self.lbl_rl_reward.setText(f"{reward:.2f}")
        self.lbl_rl_loss.setText(f"{loss:.4f}")
        self.lbl_rl_dist.setText(f"{distance:.4f} m")

    def _on_rl_finished(self, message: str) -> None:
        self.btn_train_rl.setText("Entrenar IA en Vivo")
        self.trainer.save("models/robot_policy.pt")
        self.status.showMessage(f"{message} Pesos guardados.")

    def _start_demo(self) -> None:
        if self.demo_worker and self.demo_worker.isRunning():
            self.demo_worker.stop()
        self.demo_worker = DemonstrationWorker(
            self.env,
            self.trainer.policy,
            self.trainer.obs_normalizer,
        )
        self.demo_worker.pose_step.connect(self._render_arm_state)
        self.demo_worker.episode_done.connect(
            lambda reward, reached: self.status.showMessage(
                f"Demostracion | recompensa={reward:.2f} | objetivo={'SI' if reached else 'NO'}"
            )
        )
        self.demo_worker.start()

    def _build_hybrid_tab(self) -> None:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        splitter = QSplitter(Qt.Horizontal)

        self.hybrid_plotter = QtInteractor(tab)
        self.hybrid_plotter.set_background("#0d0f12")
        self.hybrid_plotter.enable_3_lights()
        self.hybrid_plotter.add_axes()
        self._draw_metric_grid(self.hybrid_plotter)
        splitter.addWidget(self.hybrid_plotter.interactor)

        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)

        transformer_group = QGroupBox("CORTEX SIMBOLICO")
        transformer_layout = QVBoxLayout(transformer_group)
        self.btn_train_tf = QPushButton("Entrenar Transformer")
        self.btn_train_tf.clicked.connect(self._toggle_tf_training)
        transformer_layout.addWidget(self.btn_train_tf)
        self.tf_progress = QProgressBar()
        self.tf_progress.setRange(0, 35)
        transformer_layout.addWidget(self.tf_progress)
        self.lbl_tf_loss = QLabel("Perdida Cross-Entropy: -")
        transformer_layout.addWidget(self.lbl_tf_loss)
        panel_layout.addWidget(transformer_group)

        console_group = QGroupBox("CONSOLa COGNITIVA")
        console_layout = QVBoxLayout(console_group)
        self.cmd_input = QLineEdit()
        self.cmd_input.setPlaceholderText(
            "MOVE_ARM target=[0.35,0.20,0.30] o CREATE_GEAR teeth=20"
        )
        console_layout.addWidget(self.cmd_input)
        execute = QPushButton("Interpretar y Ejecutar")
        execute.setObjectName("actionButtonPrimary")
        execute.clicked.connect(self._execute_hybrid_command)
        console_layout.addWidget(execute)
        self.console_log = QTextEdit()
        self.console_log.setReadOnly(True)
        console_layout.addWidget(self.console_log)
        panel_layout.addWidget(console_group)

        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 65)
        splitter.setStretchFactor(1, 35)
        layout.addWidget(splitter)
        self.tabs.addTab(tab, "Mente Hibrida")

    def _toggle_tf_training(self) -> None:
        if self.tf_worker and self.tf_worker.isRunning():
            self.tf_worker.stop()
            self.tf_worker = None
            self.btn_train_tf.setText("Entrenar Transformer")
            return
        self.btn_train_tf.setText("Detener Entrenamiento")
        self.tf_worker = TransformerLiveTrainerWorker(
            self.transformer,
            self.tokenizer,
            self.corpus,
        )
        self.tf_worker.step_progress.connect(self._on_tf_step)
        self.tf_worker.finished_training.connect(self._on_tf_finished)
        self.tf_worker.start()

    def _on_tf_step(self, step: int, loss: float) -> None:
        self.tf_progress.setValue(step)
        self.lbl_tf_loss.setText(f"Paso {step:02d}/35 | Perdida: {loss:.4f}")

    def _on_tf_finished(self, message: str) -> None:
        self.btn_train_tf.setText("Entrenar Transformer")
        torch.save(
            {
                "config": self.transformer.config,
                "state_dict": self.transformer.state_dict(),
            },
            "models/aether_cortex.pt",
        )
        self.status.showMessage(f"{message} Pesos guardados.")

    def _execute_hybrid_command(self) -> None:
        raw_command = self.cmd_input.text().strip()
        if not raw_command:
            return
        self.console_log.append(f"\n[USUARIO]: {raw_command}")

        prompt_ids = self.tokenizer.encode(raw_command, add_bos=True, add_eos=False)
        output_ids = self.transformer.generate(
            prompt_ids,
            max_new_tokens=15,
            temperature=0.7,
            top_k=15,
            top_p=0.9,
        )
        completed = self.tokenizer.decode(output_ids).strip()
        self.console_log.append(f"[CORTEX]: {completed}")

        command = (
            completed
            if ("target=" in completed or "teeth=" in completed)
            else raw_command
        )
        if "MOVE_ARM" in command:
            match = re.search(
                r"target=\[([-\d.]+),([-\d.]+),([-\d.]+)\]",
                command,
            )
            if match:
                target = np.array([float(value) for value in match.groups()], dtype=np.float64)
                self.env.target_pos = target
                self.console_log.append(
                    f"[MOTOR]: Objetivo fijado en {np.round(target, 3).tolist()} m"
                )
                self._start_demo()
                self.tabs.setCurrentIndex(0)
            else:
                self.console_log.append("[ERROR]: Use MOVE_ARM target=[x,y,z]")
        elif "CREATE_GEAR" in command:
            self.hybrid_plotter.clear()
            gear = pv.Cylinder(radius=0.08, height=0.02, resolution=32)
            self.hybrid_plotter.add_mesh(gear, color="#e6edf3", smooth_shading=True)
            self.hybrid_plotter.reset_camera()
            self.hybrid_plotter.render()
            self.console_log.append("[3D]: Engranaje parametrico generado.")
        elif "CREATE_BOX" in command:
            self.hybrid_plotter.clear()
            box = pv.Box(bounds=[-0.05, 0.05, -0.05, 0.05, -0.05, 0.05])
            self.hybrid_plotter.add_mesh(box, color="#58a6ff", smooth_shading=True)
            self.hybrid_plotter.reset_camera()
            self.hybrid_plotter.render()
            self.console_log.append("[3D]: Prisma rectangular generado.")
        else:
            self.console_log.append("[DESPACHADOR]: Sin accion 3D mapeada.")

    def _build_sota_tab(self) -> None:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        splitter = QSplitter(Qt.Horizontal)

        sota_plotter = QtInteractor(tab)
        sota_plotter.set_background("#0d0f12")
        sota_plotter.enable_3_lights()
        sota_plotter.add_axes()
        self._draw_metric_grid(sota_plotter)
        splitter.addWidget(sota_plotter.interactor)
        self.sota_plotter = sota_plotter

        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)

        cad_group = QGroupBox("AUTO-DISEÑO CAD-FEA")
        cad_layout = QFormLayout(cad_group)
        self.spin_torque = QDoubleSpinBox()
        self.spin_torque.setRange(10.0, 500.0)
        self.spin_torque.setValue(65.0)
        cad_layout.addRow("Par transmitido (N*m):", self.spin_torque)
        self.spin_max_stress = QDoubleSpinBox()
        self.spin_max_stress.setRange(50.0, 800.0)
        self.spin_max_stress.setValue(160.0)
        cad_layout.addRow("Tensión máxima (MPa):", self.spin_max_stress)
        run_cad = QPushButton("Ejecutar bucle reflexivo")
        run_cad.setObjectName("actionButtonPrimary")
        run_cad.clicked.connect(self._run_cad_fea_loop)
        cad_layout.addRow(run_cad)
        self.txt_cad_audit = QTextEdit()
        self.txt_cad_audit.setReadOnly(True)
        cad_layout.addRow(self.txt_cad_audit)
        panel_layout.addWidget(cad_group)

        vla_group = QGroupBox("POLÍTICA VLA DE DIFUSIÓN")
        vla_layout = QVBoxLayout(vla_group)
        sample_vla = QPushButton("Muestrear trayectoria DDPM")
        sample_vla.clicked.connect(self._sample_vla)
        vla_layout.addWidget(sample_vla)
        export_policy = QPushButton("Exportar TorchScript RTOS")
        export_policy.clicked.connect(self._export_sota_policy)
        vla_layout.addWidget(export_policy)
        self.txt_vla_output = QTextEdit()
        self.txt_vla_output.setReadOnly(True)
        vla_layout.addWidget(self.txt_vla_output)
        panel_layout.addWidget(vla_group)

        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 65)
        splitter.setStretchFactor(1, 35)
        layout.addWidget(splitter)
        self.tabs.addTab(tab, "SOTA CAD-FEA / VLA")

    def _run_cad_fea_loop(self) -> None:
        spec = MechanicalSpec(
            name="Engranaje Motriz",
            target_torque_nm=self.spin_torque.value(),
            max_allowable_stress_mpa=self.spin_max_stress.value(),
            target_safety_factor=1.35,
        )
        certified, audit = self.cad_fea_loop.execute_self_correction_pipeline(spec)
        self.txt_cad_audit.clear()
        for record in audit:
            status = "CERTIFICADO" if record.certified else "RECHAZADO"
            self.txt_cad_audit.append(
                f"[{record.iteration}] {status} | "
                f"m={record.module_m * 1000:.2f} mm | "
                f"{record.max_stress_mpa:.1f} MPa | "
                f"SF={record.safety_factor:.2f}"
            )
        last = audit[-1]
        radius = (last.module_m * 18.0) / 2.0
        gear = pv.Cylinder(radius=radius, height=last.face_width_m, resolution=32)
        self.sota_plotter.clear()
        self._draw_metric_grid(self.sota_plotter)
        self.sota_plotter.add_mesh(
            gear,
            color="#2ea043" if certified else "#f85149",
            smooth_shading=True,
        )
        self.sota_plotter.reset_camera()
        self.sota_plotter.render()

    def _sample_vla(self) -> None:
        points = torch.randn(1, 100, 3, dtype=torch.float32)
        language = torch.randn(1, 128, dtype=torch.float32)
        trajectory = self.vla_policy.sample_trajectory(points, language)
        values = trajectory.squeeze(0).detach().numpy()
        self.txt_vla_output.clear()
        self.txt_vla_output.append("[TRAYECTORIA DDPM]")
        for step, action in enumerate(values):
            rendered = ", ".join(f"{value:+.3f}" for value in action)
            self.txt_vla_output.append(f"t+{step}: [{rendered}]")

    def _export_sota_policy(self) -> None:
        ok = export_model_to_torchscript(
            self.trainer.policy,
            "export/robot_policy_rtos.pt",
        )
        if ok:
            packet = SocketCanFrameEncoder.encode_joint_torques_packet(
                1,
                np.array([1.2, -0.4, 3.1, 0.0, 0.5, -0.1]),
            )
            self.status.showMessage(
                f"Policy TorchScript exportada | CAN frame: {len(packet)} bytes"
            )
        else:
            self.status.showMessage("Fallo al exportar la política TorchScript")

    def _build_polyglot_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)

        form = QFormLayout()
        language = QComboBox()
        for name in self.polyglot.SUPPORTED_LANGUAGES:
            language.addItem(name.upper(), name)
        form.addRow("Lenguaje:", language)

        kp = QDoubleSpinBox()
        kp.setRange(0.0, 100.0)
        kp.setValue(2.5)
        form.addRow("Ganancia Kp:", kp)
        panel_layout.addLayout(form)

        code_output = QTextEdit()
        code_output.setReadOnly(True)
        code_output.setStyleSheet(
            "font-family: Consolas, monospace; "
            "background: #07090b; color: #58a6ff;"
        )
        panel_layout.addWidget(code_output)

        def generate_code() -> None:
            code = self.polyglot.synthesize_pid_controller(
                lang=language.currentData(),
                kp=kp.value(),
            )
            code_output.setPlainText(code)

        generate = QPushButton("Sintetizar implementación")
        generate.setObjectName("actionButtonPrimary")
        generate.clicked.connect(generate_code)
        panel_layout.addWidget(generate)
        language.currentIndexChanged.connect(generate_code)

        layout.addWidget(panel)
        self.tabs.addTab(tab, "Laboratorio Políglota")
        generate_code()

    def _build_document_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        panel = QFrame()
        panel.setObjectName("panelFrame")
        panel_layout = QVBoxLayout(panel)

        load_button = QPushButton("Cargar documento (.txt, .md, .py, .pdf)")
        panel_layout.addWidget(load_button)
        document_label = QLabel("Ningún documento activo.")
        panel_layout.addWidget(document_label)

        learn_button = QPushButton("Asimilar en el córtex")
        learn_button.setObjectName("actionButtonPrimary")
        learn_button.setEnabled(False)
        panel_layout.addWidget(learn_button)

        progress = QProgressBar()
        progress.setRange(0, 15)
        panel_layout.addWidget(progress)

        query = QLineEdit()
        query.setPlaceholderText("Consulta semántica")
        panel_layout.addWidget(query)
        search_button = QPushButton("Consultar memoria")
        panel_layout.addWidget(search_button)
        rag_output = QTextEdit()
        rag_output.setReadOnly(True)
        rag_output.setStyleSheet(
            "font-family: Consolas, monospace; "
            "background: #07090b; color: #38d9a9;"
        )
        panel_layout.addWidget(rag_output)

        def load_document() -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Seleccionar documento",
                "",
                "Documentos (*.txt *.md *.py *.cpp *.h *.pdf)",
            )
            if not path:
                return
            try:
                text = DocumentParser.load_text(path)
            except (OSError, RuntimeError) as error:
                document_label.setText(f"Error: {error}")
                learn_button.setEnabled(False)
                return
            self.curr_doc_text = text
            chunks = DocumentParser.chunk_document(
                text,
                doc_name=Path(path).name,
            )
            count = self.doc_index.index_chunks(chunks)
            document_label.setText(
                f"Cargado: {Path(path).name} ({count} fragmentos)"
            )
            learn_button.setEnabled(True)

        def learn_document() -> None:
            if not self.curr_doc_text:
                return
            history = self.doc_learner.learn_document(
                self.curr_doc_text,
                epochs=15,
            )
            progress.setValue(15)
            loss = history[-1] if history else 0.0
            self.status.showMessage(
                f"AETHER-MIND | Asimilación completada. Pérdida: {loss:.4f}"
            )

        def search_document() -> None:
            text = query.text().strip()
            if not text:
                return
            rag_output.clear()
            for chunk, score in self.doc_index.search(text, top_k=3):
                rag_output.append(
                    f"[SIMILITUD: {score:.4f}] {chunk.doc_id}: "
                    f"{chunk.text}\n"
                )

        load_button.clicked.connect(load_document)
        learn_button.clicked.connect(learn_document)
        search_button.clicked.connect(search_document)
        layout.addWidget(panel)
        self.tabs.addTab(tab, "Aprendizaje por Documentos")

    def _build_inspector_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        norms = QGroupBox("NORMAS ACTOR-CRITIC")
        norm_layout = QVBoxLayout(norms)
        self.lbl_l1 = QLabel("Norma Capa 1: -")
        self.lbl_l2 = QLabel("Norma Capa 2: -")
        self.lbl_critic_value = QLabel("Valor V(s): -")
        norm_layout.addWidget(self.lbl_l1)
        norm_layout.addWidget(self.lbl_l2)
        norm_layout.addWidget(self.lbl_critic_value)
        layout.addWidget(norms)

        activations = QGroupBox("ACTIVACIONES MOTORAS")
        activation_layout = QVBoxLayout(activations)
        self.action_bars: List[QProgressBar] = []
        for index in range(6):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Articulacion {index + 1}:"))
            bar = QProgressBar()
            bar.setRange(-100, 100)
            bar.setValue(0)
            self.action_bars.append(bar)
            row.addWidget(bar)
            activation_layout.addLayout(row)
        layout.addWidget(activations)
        layout.addStretch()
        self.tabs.addTab(tab, "Inspector Neuronal")

    @Slot(dict)
    def _on_activations_update(self, stats: Dict) -> None:
        self.lbl_l1.setText(f"Norma Capa 1: {stats['l1_norm']:.4f}")
        self.lbl_l2.setText(f"Norma Capa 2: {stats['l2_norm']:.4f}")
        self.lbl_critic_value.setText(f"Valor V(s): {stats['val']:.4f}")
        for index, value in enumerate(stats.get("mu", [0.0] * 6)):
            if index >= len(self.action_bars):
                break
            self.action_bars[index].setValue(int(np.clip(value, -1.0, 1.0) * 100))

    def closeEvent(self, event) -> None:
        for worker in (self.rl_worker, self.demo_worker, self.tf_worker):
            if worker and worker.isRunning():
                worker.stop()
        super().closeEvent(event)
