"""Факты машины и пик памяти процесса. В журнал статьи, не в оценку голоса."""

from __future__ import annotations

import os
import platform
import re
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VMHWM = re.compile(r"^VmHWM:\s+(\d+)\s+kB\s*$", re.MULTILINE)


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
        if "rtfx" in lowered or "loaded " in lowered or "loading" in lowered:
            found.append(line)
    if len(found) > 4:
        found = found[-4:]
    return " | ".join(found)


def host_facts() -> dict[str, object]:
    """Процессор, память и версия Python. Видеокарты здесь нет: прогон CPU."""
    facts: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                facts["cpu"] = line.split(":", 1)[1].strip()
                break
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                facts["mem_total_kb"] = int(line.split()[1])
                break
    return facts
