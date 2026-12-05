"""Личное дело ребёнка и память одного звонка."""

from __future__ import annotations

from collections import deque

REPLICA_LIMIT = 80  # весь короткий звонок, не только последние реплики
_RECENT_LINES = 8
_MEMORY_KEEP = 20
_MEMORY_HEAD = 2
_MEMORY_TAIL = 16

_MEMORY_NOTE = (
    "Дальше по звонку, без нового приветствия: "
    "не переспрашивай и не задавай свой вопрос другими словами. "
    "На короткую или неясную реплику иди дальше. "
    "Не произноси предыдущую свою реплику снова. "
    "В ответе есть слово из последней реплики ребёнка."
)

class Dialogue:
    """Системный текст выбранного пресета плюс реплики этого звонка."""

    def __init__(self, system: str, name: str, facts: str, gift: str) -> None:
        # Точечные замены, чтобы не задевать другие фигурные скобки в тексте.
        self._name = name.strip() or "Ребёнок"
        self._system = (
            system
            .replace("{name}", self._name)
            .replace("{facts}", facts.strip())
            .replace("{gift}", gift.strip())
        )
        self._history: deque[tuple[str, str]] = deque(maxlen=REPLICA_LIMIT)

    def add_user(self, text: str) -> None:
        self._remember("user", text)

    def add_assistant(self, text: str) -> None:
        self._remember("assistant", text)

    def ends_with_assistant(self, text: str) -> bool:
        cleaned = text.strip()
        return bool(cleaned) and bool(self._history) and self._history[-1] == ("assistant", cleaned)

    def drop_last_assistant(self, text: str) -> None:
        """Снимает ответ, который ребёнок не услышал."""
        if self.ends_with_assistant(text):
            self._history.pop()

    def pop_last(self) -> None:
        """Снимает последнюю реплику, если ход не удалось договорить."""
        if self._history:
            self._history.pop()

    def __len__(self) -> int:
        return len(self._history)

    def messages(self) -> list[dict[str, str]]:
        """System с памятью звонка, последние реплики и текущая фраза ребёнка."""
        prior = list(self._history)
        current = ""
        if prior and prior[-1][0] == "user":
            current = prior[-1][1]
            prior = prior[:-1]
        recent = prior[-_RECENT_LINES:]
        # Recent lines already go out as chat messages. Copying them into the
        # system text spends the same context twice.
        older = prior[: len(prior) - len(recent)]
        system = self._system
        if prior:
            memory = self._memory_text(older)
            system = f"{system}\n\n{memory}" if memory else f"{system}\n\n{_MEMORY_NOTE}"
        result: list[dict[str, str]] = [{"role": "system", "content": system}]
        result.extend({"role": role, "content": text} for role, text in recent)
        if current:
            result.append({"role": "user", "content": current})
        return result

    def _remember(self, role: str, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._history.append((role, cleaned))

    def _memory_text(self, lines: list[tuple[str, str]]) -> str:
        if not lines:
            return ""
        shown = lines
        if len(lines) > _MEMORY_KEEP:
            shown = [*lines[:_MEMORY_HEAD], ("gap", ""), *lines[-_MEMORY_TAIL:]]
        rows: list[str] = []
        for role, text in shown:
            if role == "gap":
                rows.append("…")
                continue
            who = self._name if role == "user" else "Ты"
            rows.append(f"{who}: {text}")
        return _MEMORY_NOTE + "\n" + "\n".join(rows)
