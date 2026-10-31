"""Shared timing, CPU-time, and machine-state helpers for the benchmarks."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

import little_gemm as ig  # noqa: E402

RESULTS_DIR = ROOT / "bench" / "results"
THREADS = (1, 2, 4, 8, 16)

# Zen 3 (Ryzen 7 5700G): 512 KB L2 per core, 16 MB L3, dual-channel DDR4-2733.
L2_BYTES_PER_CORE = 512 * 1024
L3_BYTES = 16 * 1024 * 1024


class CpuClock:
    """Process CPU seconds summed over all threads, including spin-waiting.

    CLOCK_PROCESS_CPUTIME_ID has nanosecond resolution on Linux, fine for
    20 us kernels.
    """

    kind = "CLOCK_PROCESS_CPUTIME_ID"

    def now(self) -> float:
        return time.process_time()


class WinCpuClock:
    """Process CPU seconds summed over all threads, including spin-waiting.

    Windows GetProcessTimes ticks at 15.6 ms, too coarse for 20 us kernels.
    QueryProcessCycleTime counts cycles of all threads. Cycles are turned into
    seconds with a rate calibrated on a single busy thread at start-up.
    """

    kind = "QueryProcessCycleTime"

    def __init__(self) -> None:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.QueryProcessCycleTime.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulonglong)]
        self._k32, self._h = k32, k32.GetCurrentProcess()
        self._v = ctypes.c_ulonglong()
        c0, w0 = self._cycles(), time.perf_counter()
        while time.perf_counter() - w0 < 0.4:
            pass
        self._rate = (self._cycles() - c0) / (time.perf_counter() - w0)

    def _cycles(self) -> int:
        self._k32.QueryProcessCycleTime(self._h, ctypes.byref(self._v))
        return self._v.value

    def now(self) -> float:
        return self._cycles() / self._rate

    @property
    def rate_ghz(self) -> float:
        return self._rate / 1e9


_CLOCK: CpuClock | WinCpuClock | None = None


def clock() -> CpuClock | WinCpuClock:
    global _CLOCK
    if _CLOCK is None:
        _CLOCK = WinCpuClock() if sys.platform == "win32" else CpuClock()
    return _CLOCK


def system_state(label: str, interval: float = 1.0) -> dict:
    per_cpu = psutil.cpu_percent(interval=interval, percpu=True)
    return {
        "label": label,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cpu_percent_total": round(sum(per_cpu) / len(per_cpu), 1),
        "cpu_percent_max_core": round(max(per_cpu), 1),
        "cpu_percent_per_core": per_cpu,
    }


def wait_quiet(max_wait_s: float, threshold: float = 20.0) -> dict:
    """Poll until total CPU load stays under `threshold` percent twice in a row."""
    t0 = time.time()
    quiet = 0
    st = system_state("wait", 1.0)
    while max_wait_s > 0 and time.time() - t0 < max_wait_s:
        st = system_state("wait", 2.0)
        quiet = quiet + 1 if st["cpu_percent_total"] < threshold else 0
        if quiet >= 2:
            break
    st["waited_s"] = round(time.time() - t0, 1)
    st["quiet"] = quiet >= 2
    return st


def machine_info() -> dict:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "cpu_clock": clock().kind,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "lib_threads_max": ig.lib.little_max_threads(),
    }
    rate_ghz = getattr(clock(), "rate_ghz", None)
    if rate_ghz is not None:
        info["cpu_clock_rate_ghz"] = round(rate_ghz, 3)
    return info


def summarize(values: list[float]) -> dict:
    med = statistics.median(values)
    return {
        "median": med,
        "min": min(values),
        "max": max(values),
        "spread_pct": (max(values) - min(values)) / med * 100.0 if med else 0.0,
    }


def measure(call, repeats: int = 5, min_time: float = 0.08, max_reps: int = 200000,
            spread_target: float = 20.0, max_attempts: int = 3) -> dict:
    """Time `call()`. Returns wall and CPU seconds per call, per repeat.

    Other workers share the CPU. A set of 5 repeats whose (max - min) / median
    exceeds `spread_target` percent is run again, up to `max_attempts` sets.
    The set with the smallest spread is kept and its spread is reported.
    """
    clk = clock()
    call()
    call()
    t0 = time.perf_counter()
    call()
    one = max(time.perf_counter() - t0, 1e-7)
    reps = int(min(max(1, min_time / one), max_reps))
    best = None
    for attempt in range(1, max_attempts + 1):
        wall, cpu = [], []
        for _ in range(repeats):
            c0, w0 = clk.now(), time.perf_counter()
            for _ in range(reps):
                call()
            w1, c1 = time.perf_counter(), clk.now()
            wall.append((w1 - w0) / reps)
            cpu.append((c1 - c0) / reps)
        spread = summarize(wall)["spread_pct"]
        if best is None or spread < best["spread_pct"]:
            best = {"reps": reps, "wall_s": wall, "cpu_s": cpu, "spread_pct": spread}
        if spread <= spread_target:
            break
    best["attempts"] = attempt
    return best


def binding_overhead_s() -> float:
    """Cost of one ctypes call with 7 integer arguments, in seconds."""
    f = partial(ig.lib.little_noop, 1, 2, 3, 4, 5, 6, 7)
    return statistics.median(measure(f, repeats=5, min_time=0.05)["wall_s"])


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n}"


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def load_json(path: Path):
    return json.loads(path.read_text())
