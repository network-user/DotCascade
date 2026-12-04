"""Журнал статуса прогона. Файл можно читать, пока прогон ещё идёт."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    """Время события: ISO UTC с суффиксом Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _idle() -> dict:
    return {
        "updated": "",
        "stage": "",
        "state": "idle",
        "detail": "",
        "events": [],
    }


class StatusBoard:
    """Один JSON-файл: текущий этап и список событий с начала прогона."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def begin(self, detail: str = "") -> dict:
        """Start a new run without carrying stale events from the previous status file."""
        self._write(_idle())
        return self.update("run", "running", detail)

    def update(self, stage: str, state: str, detail: str = "") -> dict:
        """Добавляет событие и атомарно переписывает файл. Возвращает весь документ."""
        document = self._read()
        stamp = _utc_now()
        events = list(document["events"])
        events.append(
            {
                "time": stamp,
                "stage": stage,
                "state": state,
                "detail": detail,
            }
        )
        written = {
            "updated": stamp,
            "stage": stage,
            "state": state,
            "detail": detail,
            "events": events,
        }
        self._write(written)
        return written

    def snapshot(self) -> dict:
        """Читает документ с диска. Если файла нет, состояние idle и пустой журнал."""
        if not self.path.is_file():
            return _idle()
        return self._read()

    def _read(self) -> dict:
        if not self.path.is_file():
            return _idle()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("events"), list):
            raise ValueError(f"Журнал статуса повреждён: {self.path}")
        return data

    def _write(self, document: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        # Временный файл в том же каталоге: os.replace атомарен только на одном томе.
        fd, name = tempfile.mkstemp(prefix=f"{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        tmp = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self.path)
