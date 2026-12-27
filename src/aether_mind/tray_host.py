"""Desktop OS System Tray using bundle-safe asset_path (works inside PyInstaller bundles)."""

from __future__ import annotations
from typing import Callable, Optional

from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QSystemTrayIcon

from .paths import asset_path


def load_desktop_icon() -> QIcon:
    ico = asset_path("aether_icon.png")
    if ico.exists():
        return QIcon(str(ico))
    pix = QPixmap(64, 64)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor("#1f6feb"))
    p.setPen(QColor("#58a6ff"))
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setPen(QColor("#ffffff"))
    p.drawText(pix.rect(), 0x0084, "AM")
    p.end()
    return QIcon(pix)


def attach_system_tray(
    app: QApplication,
    window: QMainWindow,
    on_quick_launch: Optional[Callable[[], None]] = None,
) -> Optional[QSystemTrayIcon]:
    if not QSystemTrayIcon.isSystemTrayAvailable():
        return None
    tray = QSystemTrayIcon(load_desktop_icon(), app)
    tray.setToolTip("AETHER-MIND — Qwen2.5-Coder Desktop")
    menu = QMenu()
    act_show = QAction("Abrir Studio completo", menu)
    act_show.triggered.connect(lambda: (window.showNormal(), window.activateWindow()))
    menu.addAction(act_show)
    if on_quick_launch is not None:
        act_quick = QAction("Ventana rapida (Quick Ask)", menu)
        act_quick.triggered.connect(on_quick_launch)
        menu.addAction(act_quick)
    act_hide = QAction("Ocultar en bandeja", menu)
    act_hide.triggered.connect(window.hide)
    menu.addAction(act_hide)
    menu.addSeparator()
    act_quit = QAction("Salir", menu)
    act_quit.triggered.connect(app.quit)
    menu.addAction(act_quit)
    tray.setContextMenu(menu)
    tray.activated.connect(lambda r: window.showNormal() if r == QSystemTrayIcon.Trigger else None)
    tray.show()
    return tray
