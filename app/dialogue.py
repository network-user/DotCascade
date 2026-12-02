"""Личное дело ребёнка и скользящая история разговора."""

from __future__ import annotations

from collections import deque
from pathlib import Path

REPLICA_LIMIT = 16  # восемь коротких обменов в контексте модели

class Dialogue:
    """Системный текст из persona\\system.txt плюс последние реплики диалога."""

    def __init__(self, persona_dir: Path, name: str, facts: str, gift: str) -> None:
        template = (persona_dir / "system.txt").read_text(encoding="utf-8")
        # Точечные замены, чтобы не задевать другие фигурные скобки в тексте.
        self._system = (
            template
            .replace("{name}", name.strip())
            .replace("{facts}", facts.strip())
            .replace("{gift}", gift.strip())
        )
        self._history: deque[tuple[str, str]] = deque(maxlen=REPLICA_LIMIT)

    def add_user(self, text: str) -> None:
        self._history.append(("user", text.strip()))

    def add_assistant(self, text: str) -> None:
        self._history.append(("assistant", text.strip()))

    def pop_last(self) -> None:
        """Снимает последнюю реплику, если ход не удалось договорить."""
        if self._history:
            self._history.pop()

    def messages(self) -> list[dict[str, str]]:
        """Сообщения для llama: system + история (системный текст в историю не входит)."""
        result: list[dict[str, str]] = [{"role": "system", "content": self._system}]
        result.extend({"role": role, "content": text} for role, text in self._history)
        return result
