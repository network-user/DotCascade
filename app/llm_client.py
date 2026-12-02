"""Короткий ответ текстового агента без рассуждений."""

from __future__ import annotations

from text_agent import Route, TextAgentError, complete, current_route

NO_THINK_SUFFIX = " /no_think"

class LlmError(RuntimeError):
    """Текстовая модель недоступна или вернула неожиданный ответ."""

def answer(messages: list[dict[str, str]], route: Route | None = None) -> str:
    """Один ход модели. Возвращает content без блока рассуждения."""
    route = route or current_route()
    payload_messages = messages
    if route.provider == "local":
        payload_messages = [
            _no_think(message) if message.get("role") == "user" else message
            for message in messages
        ]
    try:
        content, finish = complete(payload_messages, route)
    except TextAgentError as exc:
        raise LlmError(str(exc)) from exc

    if finish == "length":
        content = _drop_unfinished_tail(content)

    # Only content is spoken. The reasoning field is not read.
    text = _cut_think(content)
    text = _polish_spoken(text, messages)
    if not text:
        raise LlmError("Модель вернула пустой ответ после вырезания рассуждений")
    return text

def _no_think(message: dict[str, str]) -> dict[str, str]:
    patched = dict(message)
    patched["content"] = message.get("content", "") + NO_THINK_SUFFIX
    return patched

def _polish_spoken(text: str, messages: list[dict[str, str]]) -> str:
    """Одно или два предложения. Повтор вопроса и вторая присказка подряд снимаются."""
    previous = _last_assistant(messages)
    spoken = _strip_repeated_opener(text, previous)
    opener_removed = spoken != text
    sentences = _sentences(spoken)
    if not sentences:
        if opener_removed and _sentences(text):
            return _fallback_line(previous)
        return ""
    prior = _prior_questions(messages)
    kept: list[str] = []
    dropped_question = False
    for sentence in sentences:
        if sentence.endswith("?") and any(_same_question(sentence, old) for old in prior):
            dropped_question = True
            continue
        kept.append(sentence)
        if len(kept) == 2:
            break
    result = " ".join(kept).strip()
    if result:
        return result
    if dropped_question or opener_removed:
        # An empty line is not spoken: the server would fail the turn.
        # What remains is a repeated question, so a short reply stands in.
        return _fallback_line(previous)
    return ""


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in ".!?…":
            piece = "".join(buf).strip()
            buf = []
            if piece:
                parts.append(piece)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _norm_sentence(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-"})
_AFTER_OPENER = " \t\r\n,;:!?….\"'«»-—"
_OPENERS = (
    ("ho", ("хо-хо-хо", "хо хо хо", "хохохо")),
    ("look", ("смотри-ка", "смотри ка")),
    ("crunch", ("хрум",)),
    ("he", ("хе-хе", "хе хе", "хехе")),
)
_LEAD_GROUPS = (
    ("а", "что"),
    ("ну", "что"),
    ("и", "что"),
    ("так", "что"),
    ("а", "ну"),
    ("ну", "а"),
    ("ну", "и"),
    ("а", "скажи"),
    ("ну", "скажи"),
    ("скажи", "ка"),
    ("хо", "хо", "хо"),
    ("смотри", "ка"),
    ("хе", "хе"),
)
_LEAD_ONE = frozenset({
    "а", "ну", "и", "так", "да", "вот", "слушай", "послушай",
    "хрум", "хохохо", "хехе", "ох", "ах", "ой",
})
_SKIP = frozenset({"же", "ведь", "хм", "эм", "мм", "угу", "ага", "ка"})
_PREP = frozenset({"в", "к", "с", "у", "о"})
_FALLBACK = "Слышу тебя."
_FALLBACK_NEXT = "Я рядом."


def _fold(text: str) -> str:
    return text.lower().replace("ё", "е").translate(_DASHES)


def _last_assistant(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return ""


def _prior_questions(messages: list[dict[str, str]]) -> list[str]:
    """Вопросы персонажа из реплик и из строк памяти «Ты:» в системном тексте."""
    found: list[str] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            found.extend(_questions_in(content))
        elif role == "system":
            # Older replies stay in the system text as "Ты:" lines, not as
            # assistant messages, and still count as questions already asked.
            for line in content.splitlines():
                row = line.strip()
                if row.startswith("Ты:"):
                    found.extend(_questions_in(row[3:]))
    return found


def _questions_in(text: str) -> list[str]:
    return [sentence for sentence in _sentences(text) if sentence.endswith("?")]


def _opener_at_start(text: str) -> tuple[str, int] | None:
    folded = _fold(text)
    offset = len(folded) - len(folded.lstrip())
    head = folded[offset:]
    for kind, variants in _OPENERS:
        for variant in variants:
            if not head.startswith(variant):
                continue
            end = len(variant)
            if end < len(head) and head[end].isalpha():
                continue
            return kind, offset + end
    return None


def _strip_repeated_opener(text: str, previous: str) -> str:
    """Убирает присказку в начале, если предыдущая реплика уже так началась."""
    current = _opener_at_start(text)
    prior = _opener_at_start(previous)
    if current is None or prior is None or current[0] != prior[0]:
        return text
    return text[current[1]:].lstrip(_AFTER_OPENER)


def _content_tokens(sentence: str) -> list[str]:
    folded = _fold(sentence).replace("-", " ")
    chars = [ch if ch.isalpha() or ch.isspace() else " " for ch in folded]
    tokens = "".join(chars).split()
    while tokens:
        grouped = False
        for group in _LEAD_GROUPS:
            size = len(group)
            if tuple(tokens[:size]) == group:
                del tokens[:size]
                grouped = True
                break
        if grouped:
            continue
        if tokens[0] in _LEAD_ONE:
            del tokens[:1]
            continue
        break
    return [token for token in tokens if token not in _SKIP and token not in _PREP]


def _token_eq(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 4:
        return False
    shared = 0
    for a, b in zip(left, right):
        if a != b:
            break
        shared += 1
    # A shared prefix of four letters covers "ждал" and "ждала" without
    # treating "зима" and "снег" as one word.
    return shared >= 4 and abs(len(left) - len(right)) <= 3


def _match_count(left: list[str], right: list[str]) -> int:
    used: set[int] = set()
    found = 0
    for token in left:
        for index, other in enumerate(right):
            if index in used or not _token_eq(token, other):
                continue
            used.add(index)
            found += 1
            break
    return found


def _same_question(left: str, right: str) -> bool:
    """Тот же вопрос, даже если слова переставлены или спереди стоит «а что»."""
    a = _content_tokens(left)
    b = _content_tokens(right)
    if not a or not b:
        return False
    if len(a) > len(b):
        a, b = b, a
    matched = _match_count(a, b)
    if matched != len(a):
        return False
    extra = len(b) - len(a)
    if extra == 0:
        return True
    # The shorter line has to be the whole question, not two shared pronouns.
    return len(a) >= 3 and extra <= 2


def _fallback_line(previous: str) -> str:
    """Короткая реплика, когда после отсечения повтора говорить больше нечего."""
    if _norm_sentence(previous).startswith(_norm_sentence(_FALLBACK)):
        return _FALLBACK_NEXT
    return _FALLBACK


def _drop_unfinished_tail(text: str) -> str:
    """Ответ, обрезанный по лимиту токенов, сводится к последней законченной фразе."""
    cut = max((text.rfind(mark) for mark in ".!?…"), default=-1)
    if cut == -1 or cut == len(text) - 1:
        return text
    return text[: cut + 1].strip()

# The tags are built from pieces so this file does not hold a raw think-tag pair.
_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "<" + "/" + "think" + ">"


def _cut_think(text: str) -> str:
    """Убирает блок рассуждения. Без закрывающего тега остаётся только текст до него."""
    if _THINK_OPEN not in text:
        return text.strip()
    head, tail = text.split(_THINK_OPEN, 1)
    if _THINK_CLOSE in tail:
        return (head + tail.split(_THINK_CLOSE, 1)[1]).strip()
    return head.strip()
