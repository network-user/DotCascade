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

    # В речь идёт только content. Поле reasoning не читается.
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
    """Одно-два живых предложения: без третьего вопроса и без повторной концовки."""
    sentences = _sentences(text)
    if not sentences:
        return ""
    asked = set()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for sentence in _sentences(message.get("content") or ""):
            if sentence.endswith("?"):
                asked.add(_norm_sentence(sentence))
    if len(sentences) > 2:
        sentences = sentences[:2]
    if sentences and sentences[-1].endswith("?") and _norm_sentence(sentences[-1]) in asked:
        sentences.pop()
    return " ".join(sentences).strip()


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


def _drop_unfinished_tail(text: str) -> str:
    """Ответ, обрезанный по лимиту токенов, сводится к последней законченной фразе."""
    cut = max((text.rfind(mark) for mark in ".!?…"), default=-1)
    if cut == -1 or cut == len(text) - 1:
        return text
    return text[: cut + 1].strip()

# Теги собраны из кусков, чтобы файл не содержал сырую пару скобок.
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
