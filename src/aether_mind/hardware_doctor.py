"""Hardware auto-detection for AMD (ROCm/Vulkan), Intel (oneAPI/Vulkan), NVIDIA, Apple and CPU."""

from __future__ import annotations
import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass
class HardwareReport:
    os_name: str
    cpu_cores: int
    ram_gb: float
    gpus: List[str]
    vendor: str
    recommended_qwen: str
    torch_backend: str
    ollama_installed: bool
    docker_ready: bool
    cpp_compiler: str
    has_pytest: bool
    has_mypy: bool
    has_tree_sitter: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _total_ram_gb() -> float:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024 ** 3), 1)
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        return 8.0


def _detect_gpus() -> List[str]:
    sys_name = platform.system()
    try:
        if sys_name == "Linux" and shutil.which("lspci"):
            out = subprocess.run(["lspci"], text=True, capture_output=True, timeout=3, check=False).stdout
            return [ln.strip() for ln in out.splitlines() if any(k in ln.lower() for k in ("vga", "3d", "display"))]
        if sys_name == "Windows":
            cmd = ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | ForEach-Object {$_.Name}"]
            out = subprocess.run(cmd, text=True, capture_output=True, timeout=4, check=False).stdout
            return [ln.strip() for ln in out.splitlines() if ln.strip()]
        if sys_name == "Darwin" and shutil.which("system_profiler"):
            out = subprocess.run(["system_profiler", "SPDisplaysDataType"], text=True, capture_output=True, timeout=4, check=False).stdout
            return [ln.strip() for ln in out.splitlines() if "Chipset Model:" in ln]
    except Exception:
        return []
    return []


def _classify_vendor(gpus: List[str]) -> str:
    joined = " ".join(gpus).lower()
    if any(k in joined for k in ("amd", "radeon", "ati")):
        return "amd"
    if any(k in joined for k in ("intel", "arc", "iris", "uhd")):
        return "intel"
    if any(k in joined for k in ("nvidia", "geforce", "rtx", "quadro", "tesla")):
        return "nvidia"
    if "apple" in joined:
        return "apple"
    return "cpu"


def _detect_torch_backend() -> str:
    try:
        import torch
        if getattr(torch.version, "hip", None) and torch.cuda.is_available():
            return "amd-rocm"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "intel-xpu"
        if torch.cuda.is_available():
            return "nvidia-cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "apple-mps"
        return "cpu"
    except Exception:
        return "not-installed"


def run_hardware_doctor(docker_image: str = "aether-sandbox:latest") -> HardwareReport:
    ram = _total_ram_gb()
    gpus = _detect_gpus()
    vendor = _classify_vendor(gpus)
    rec_model = "qwen2.5-coder:7b" if ram >= 12.0 else "qwen2.5-coder:3b"
    docker_bin = shutil.which("docker")
    docker_ready = False
    if docker_bin:
        docker_ready = subprocess.run(
            [docker_bin, "image", "inspect", docker_image],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4, check=False
        ).returncode == 0
    try:
        import tree_sitter  # noqa: F401
        has_ts = True
    except Exception:
        has_ts = False

    return HardwareReport(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_cores=os.cpu_count() or 1,
        ram_gb=ram,
        gpus=gpus or ["No detectada (modo CPU/iGPU)"],
        vendor=vendor,
        recommended_qwen=rec_model,
        torch_backend=_detect_torch_backend(),
        ollama_installed=shutil.which("ollama") is not None,
        docker_ready=docker_ready,
        cpp_compiler=shutil.which("clang++") or shutil.which("g++") or "none",
        has_pytest=shutil.which("pytest") is not None,
        has_mypy=shutil.which("mypy") is not None,
        has_tree_sitter=has_ts,
    )
