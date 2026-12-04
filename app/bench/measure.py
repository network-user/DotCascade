"""Факты машины и пик памяти процесса. В журнал статьи, не в оценку голоса."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VMHWM = re.compile(r"^VmHWM:\s+(\d+)\s+kB\s*$", re.MULTILINE)
_LOAD_SECONDS = re.compile(r"\bload_seconds=([0-9]+(?:\.[0-9]+)?)")
_INFERENCE_SECONDS = re.compile(r"\binference_seconds=([0-9]+(?:\.[0-9]+)?)")


def plain(text: str) -> str:
    """Убирает цвет терминала, чтобы строка замера читалась в таблице."""
    return _ANSI.sub("", text).replace("\x00", "")


def parse_vmhwm(text: str) -> int | None:
    """Пик резидентной памяти из /proc/<pid>/status, в килобайтах."""
    matched = _VMHWM.search(text)
    if matched is None:
        return None
    return int(matched.group(1))


def vmhwm_kb(pid: int) -> int | None:
    """Текущий пик процесса. Нет /proc — нет цифры, это не ошибка прогона."""
    path = Path("/proc") / str(pid) / "status"
    try:
        return parse_vmhwm(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def timing_lines(stderr: str) -> str:
    """Строки загрузки и RTFx. Остальной stderr остаётся в файле рядом с WAV."""
    found: list[str] = []
    for raw in plain(stderr).splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        lowered = line.lower()
        if (
            "rtfx" in lowered or "loaded " in lowered or "loading" in lowered
            or "load_seconds=" in lowered or "inference_seconds=" in lowered
        ):
            found.append(line)
    if len(found) > 4:
        found = found[-4:]
    return " | ".join(found)


def model_phase_times(stderr: str) -> tuple[float | None, float | None]:
    """Return explicit cold-load and model-inference durations when a runner reports them."""
    plain_stderr = plain(stderr)
    load_matches = _LOAD_SECONDS.findall(plain_stderr)
    inference_matches = _INFERENCE_SECONDS.findall(plain_stderr)
    load = float(load_matches[-1]) if load_matches else None
    inference = float(inference_matches[-1]) if inference_matches else None
    return load, inference


def host_facts() -> dict[str, object]:
    """Capture host and container limits alongside model measurements."""
    facts: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
    }
    try:
        facts["affinity_cpus"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                facts["cpu"] = line.split(":", 1)[1].strip()
                break
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, raw = line.split(":", 1)
                facts[f"mem_{key[3:].lower()}_kb"] = int(raw.split()[0])
    for path, key in (
        (Path("/sys/fs/cgroup/memory.max"), "cgroup_memory_limit_bytes"),
        (Path("/sys/fs/cgroup/memory.current"), "cgroup_memory_current_bytes"),
    ):
        try:
            value = path.read_text(encoding="utf-8").strip()
            facts[key] = int(value) if value != "max" else None
        except (OSError, ValueError):
            pass
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = cpu_max.read_text(encoding="utf-8").split()[:2]
        if quota != "max":
            facts["cgroup_cpu_quota_cores"] = int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    gpu = _gpu_line()
    if gpu:
        facts["gpu"] = gpu
    return facts


def _gpu_line() -> str | None:
    """Имя и память карты, если nvidia-smi отвечает. Нет карты - поля нет."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    line = completed.stdout.strip().splitlines()
    if not line or not line[0].strip():
        return None
    return line[0].strip()
