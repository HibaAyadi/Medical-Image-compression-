"""Hardware description and per-case GPU monitoring (works for in-process and subprocess models)."""
import os
import platform
import socket
import subprocess
import threading
import time

import numpy as np

import config


def detect_device(requested="auto"):
    if requested in ("gpu", "cpu"):
        return requested
    try:
        import torch
        return "gpu" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _gpu_index():
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return first if first.isdigit() else "0"


def _smi(query):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits",
                              "-i", _gpu_index()], capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    except Exception:
        pass
    return None


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _ram_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    return float("nan")


def hardware_info(device):
    info = dict(hostname=socket.gethostname(), device=device, cpu_model=_cpu_model(),
                cpu_count=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                ram_total_gb=_ram_gb(), python=platform.python_version(),
                gpu_name="none", gpu_mem_total_mb=float("nan"), gpu_driver="", cuda_version="", torch_version="")
    if device == "gpu":
        q = _smi("name,memory.total,driver_version")
        if q:
            info.update(gpu_name=q[0], gpu_mem_total_mb=float(q[1]), gpu_driver=q[2])
    try:
        import torch
        info.update(torch_version=torch.__version__, cuda_version=str(torch.version.cuda))
        if device == "gpu" and info["gpu_name"] == "none" and torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


class GpuMonitor:
    """Polls nvidia-smi while a case runs. Gives peak memory (MB, whole device), the baseline before the case,
    and mean utilization. Values are NaN when nvidia-smi is not available (CPU run)."""

    def __init__(self, interval=None):
        self.interval = interval or config.GPU_POLL_S
        self.peak_mb = self.baseline_mb = self.util_mean_pct = float("nan")
        self._mem, self._util = [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        q = _smi("memory.used,utilization.gpu")
        if q:
            try:
                self._mem.append(float(q[0]))
                self._util.append(float(q[1]))
            except ValueError:
                pass

    def _run(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        if self._mem:
            self.baseline_mb = self._mem[0]
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=2)
            self._sample()
        if self._mem:
            self.peak_mb = float(max(self._mem))
            self.util_mean_pct = float(np.mean(self._util))
        return False
