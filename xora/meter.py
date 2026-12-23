"""Live numbers about the machine: graphics card, processor, memory and disk. Nothing about any job.

Reading them costs a few milliseconds of one processor core and nothing on the graphics card. Xora asks only while
its Queue screen is open, so the work of the models does not notice it.
"""

import asyncio
import contextlib
import os
import shutil
import time
from pathlib import Path

from .settings import BIG, RAM

# One answer is shared by everyone who asks within this many seconds.
FRESH_S = 1.0


def _read(path: str) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _cores() -> float:
    """Processor cores this server may use. A rented container often gets only some of the machine."""
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    if len(quota) == 2 and quota[0] != "max":
        with contextlib.suppress(ValueError):
            return max(0.1, int(quota[0]) / int(quota[1]))
    return float(os.cpu_count() or 1)


def _cpu_seconds() -> float | None:
    """Processor time used so far: by this container when Linux tells, otherwise by the whole machine."""
    for line in _read("/sys/fs/cgroup/cpu.stat").splitlines():
        if line.startswith("usage_usec"):
            return int(line.split()[1]) / 1e6
    first = _read("/proc/stat").split("\n", 1)[0].split()
    if first[:1] == ["cpu"]:
        ticks = [int(x) for x in first[1:]]
        busy = sum(ticks) - ticks[3] - (ticks[4] if len(ticks) > 4 else 0)  # Without idle and waiting for the disk.
        return busy / (os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100) / max(1, os.cpu_count() or 1) * _cores()
    return None


def _ram() -> tuple[int, int]:
    """Bytes used and bytes this server may use."""
    info = {}
    for line in _read("/proc/meminfo").splitlines():
        name, _, rest = line.partition(":")
        with contextlib.suppress(ValueError, IndexError):
            info[name] = int(rest.split()[0]) * 1024
    total, used = info.get("MemTotal", 0), info.get("MemTotal", 0) - info.get("MemAvailable", 0)
    limit, now = _read("/sys/fs/cgroup/memory.max").strip(), _read("/sys/fs/cgroup/memory.current").strip()
    if limit.isdigit() and int(limit) < total:
        total = int(limit)
        if now.isdigit():
            # The page cache counts here too, but Linux gives it back when needed.
            cache = next((int(x.split()[1]) for x in _read("/sys/fs/cgroup/memory.stat").splitlines() if x.startswith("file ")), 0)
            used = max(0, int(now) - cache)
    return used, total


def _space(path: Path) -> dict | None:
    try:
        u = shutil.disk_usage(path)
    except OSError:
        return None
    return {"used": u.used, "total": u.total}


async def _card() -> dict | None:
    """Use, memory, heat and power of the graphics card, from the NVIDIA driver."""
    fields = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        p = await asyncio.create_subprocess_exec(
            "nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        out, _ = await asyncio.wait_for(p.communicate(), 5)
    except (OSError, TimeoutError):
        return None
    row = out.decode(errors="replace").strip().splitlines()[:1]
    if not row:
        return None

    def num(x: str) -> float | None:
        try:
            return float(x)
        except ValueError:  # "[N/A]" on some cards.
            return None

    use, used, total, temp, power, most = (num(x.strip()) for x in (row[0].split(",") + [""] * 6)[:6])
    mib = 1024 * 1024
    return {
        "use": use or 0.0,
        "memUsed": int((used or 0) * mib),
        "memTotal": int((total or 0) * mib),
        "temp": temp,
        "power": power,
        "powerMax": most,
    }


class Meter:
    def __init__(self) -> None:
        self.last: tuple[float, float] | None = None  # (when, processor seconds)
        self.cached: tuple[float, dict] | None = None
        self.lock = asyncio.Lock()

    def _cpu(self) -> float:
        now, used = time.monotonic(), _cpu_seconds()
        if used is None:
            return 0.0
        was, self.last = self.last, (now, used)
        if not was or now <= was[0]:
            return 0.0
        return max(0.0, min(100.0, (used - was[1]) / (now - was[0]) / _cores() * 100))

    async def read(self) -> dict:
        async with self.lock:
            if self.cached and time.monotonic() - self.cached[0] < FRESH_S:
                return self.cached[1]
            used, total = _ram()
            out = {
                "at": time.time(),
                "gpu": await _card(),
                "cpu": round(self._cpu(), 1),
                "cores": round(_cores(), 1),
                "ram": {"used": used, "total": total},
                "jobs": _space(RAM) if RAM.exists() else None,
                "disk": _space(BIG) if BIG.exists() else None,
            }
            self.cached = (time.monotonic(), out)
            return out
