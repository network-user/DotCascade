"""Текстовый агент каскада: локальная llama.cpp или OpenAI-совместимый API.

Токен на диск попадает только через DPAPI текущего пользователя Windows.
В text-agent.json его нет.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

PERSONA_DIR = Path(__file__).resolve().parents[1] / "persona"
SETTINGS_PATH = PERSONA_DIR / "text-agent.json"
TOKEN_PATH = PERSONA_DIR / "text-agent.token"

LOCAL_BASE = "http://127.0.0.1:8092/v1"
DEEPSEEK_BASE = "https://api.deepseek.com/v1"
PROVIDERS = ("local", "deepseek", "custom")
# Имена как в каталоге чатов: пользователь выбирает модель, а не слово «локальная».
DEEPSEEK_CHOICES: tuple[dict[str, str], ...] = (
    {
        "id": "deepseek-chat",
        "label": "DeepSeek Chat",
        "detail": "По API. Короткий ответ и память этого звонка.",
    },
    {
        "id": "deepseek-reasoner",
        "label": "DeepSeek Reasoner",
        "detail": "По API. Долго думает, для живого звонка обычно не подходит.",
    },
)


@dataclass(frozen=True)
class LocalChat:
    """Чат-модель каталога. Файл ищется в models/ по имени, без скачивания."""

    id: str
    label: str
    detail: str
    filename: str
    params: str


# Тот же набор, что у чата DotAudio: от лёгкой к тяжёлой. В списке они есть всегда.
# Отвечать может только та, чей файл сейчас загружен в llama.cpp.
LOCAL_CHATS: tuple[LocalChat, ...] = (
    LocalChat(
        "qwen3-1.7b",
        "Qwen3 1.7B",
        "Лёгкая, отвечает и на слабом процессоре",
        "Qwen3-1.7B-Q4_K_M.gguf",
        "1,7 млрд параметров",
    ),
    LocalChat(
        "vikhr-gemma-2b",
        "Vikhr Gemma 2B",
        "Дообучена на русском, без режима размышления",
        "Vikhr-Gemma-2B-instruct-Q4_K_M.gguf",
        "2,6 млрд параметров",
    ),
    LocalChat(
        "qwen3-4b",
        "Qwen3 4B",
        "Обычная: держит контекст звонка и русский",
        "Qwen3-4B-Q4_K_M.gguf",
        "4 млрд параметров",
    ),
    LocalChat(
        "gemma-3-4b",
        "Gemma 3 4B",
        "Обычная, без размышления: короче и предсказуемее",
        "gemma-3-4b-it-Q4_K_M.gguf",
        "4,3 млрд параметров",
    ),
    LocalChat(
        "qwen3-8b",
        "Qwen3 8B",
        "Точная: лучше держит длинный разговор",
        "Qwen3-8B-Q4_K_M.gguf",
        "8 млрд параметров",
    ),
    LocalChat(
        "qwen3-14b",
        "Qwen3 14B",
        "Тяжёлая: для машины с большой видеопамятью",
        "Qwen3-14B-Q4_K_M.gguf",
        "14 млрд параметров",
    ),
)
DEFAULT_LOCAL_ID = "qwen3-4b"

_MAX_MODELS = 250
_MAX_MODEL_ID = 200
_MAX_EXTRA = 1000
_MAX_TOKEN = 512
_MAX_BODY = 512 * 1024
_LIST_TIMEOUT = 20
_LOCAL_CHAT_TIMEOUT = 180
_REMOTE_CHAT_TIMEOUT = 45
_UI_FORBIDDEN = 0x1

_LOCK = threading.Lock()
_local_cache: tuple[float, list[dict[str, str]]] | None = None


class TextAgentError(RuntimeError):
    """Сервис текста не ответил так, как ждёт каскад."""


class AuthError(TextAgentError):
    """Токен не принят. Новые настройки в этом случае не сохраняются."""


@dataclass(frozen=True)
class Route:
    """Снимок текстовой модели на один звонок. Токена здесь нет."""

    provider: str
    base_url: str
    model: str
    extra: str


def public_settings() -> dict:
    """Настройки для страницы. Токена в словаре нет, только признак token_set."""
    with _LOCK:
        settings = _read_settings()
        token_set = _token_is_set()
    return _public(settings, token_set, choice_list(settings, token_set))


def save_settings(data: dict) -> dict:
    """Пишет выбор модели. Новый токен сохраняется после удачного списка, не до него."""
    if not isinstance(data, dict):
        raise ValueError("Нужен JSON-объект настроек текстовой модели")
    with _LOCK:
        current = _read_settings()
        provider = data.get("provider", current["provider"])
        if provider not in PROVIDERS:
            raise ValueError("Неизвестный провайдер текстовой модели")
        base_url = canonical_base(provider, data.get("base_url", current["base_url"]))
        extra = _clean_extra(data.get("extra", current["extra"]))
        # Модель из списка сама выбирает сервис. Сохранение подключения без новой
        # модели оставляет сервис, который прислала форма, и подставляет его модель.
        model_sent = _clean_model(data.get("model")) if "model" in data else ""
        model = model_sent or current["model"] or (DEFAULT_LOCAL_ID if provider == "local" else "")

        clear_token = False
        new_token: str | None = None
        if "token" in data:
            raw = data.get("token")
            if not isinstance(raw, str):
                raise ValueError("Токен должен быть строкой")
            raw = raw.strip()
            if raw:
                _validate_token(raw)
                new_token = raw
            else:
                clear_token = True

        refresh = bool(data.get("refresh")) or new_token is not None
        models = list(current["models"])
        if refresh:
            token = new_token
            if token is None and not clear_token and provider != "local":
                token = _read_token()
            if provider != "local" and not token:
                raise ValueError("Нужен токен текстовой модели")
            try:
                models = fetch_models(provider, base_url, None if provider == "local" else token)
            except AuthError:
                if new_token is not None:
                    raise
                raise

        if model_sent and not refresh:
            provider, base_url, model = _align_choice(provider, base_url, model, models)
        else:
            provider, base_url, model = _snap_to_provider(provider, base_url, model, models)
        choices = choice_list(
            {"provider": provider, "models": models, "model": model, "base_url": base_url, "extra": extra},
            _token_is_set() or new_token is not None,
        )
        if model == "local":
            ready = _ready_local(choices)
            if ready is None:
                raise ValueError("На этом компьютере сейчас не отвечает ни одна текстовая модель.")
            model = ready["id"]
        known = {item["id"] for item in models}
        known.update(item["id"] for item in choices)
        if model not in known:
            if data.get("model") and not refresh:
                raise ValueError("Неизвестная текстовая модель")
            model = models[0]["id"] if models else ""
        if not model:
            raise ValueError("Выберите текстовую модель")
        picked = next((item for item in choices if item["id"] == model), None)
        if picked and picked.get("provider") == "local" and picked.get("ready") != "true":
            raise ValueError(
                "Эта модель сейчас не отвечает на компьютере. Выберите загруженную или модель по API."
            )

        if new_token is not None:
            _write_token(new_token)
        elif clear_token:
            _delete_token()

        saved = {
            "provider": provider,
            "base_url": base_url,
            "model": model,
            "models": models,
            "extra": extra,
        }
        _write_settings(saved)
        token_set = _token_is_set()
        return _public(saved, token_set, choice_list(saved, token_set))


def resolve_route(model_id: str | None) -> Route:
    """Модель звонка из каталога. «local» означает ту, что сейчас отвечает на компьютере."""
    with _LOCK:
        settings = _read_settings()
        token_set = _token_is_set()
    choices = choice_list(settings, token_set)
    by_id = {item["id"]: item for item in choices}
    chosen = _clean_model(model_id) or settings["model"] or "local"
    if chosen == "local":
        ready = _ready_local(choices)
        chosen = ready["id"] if ready else ""
    item = by_id.get(chosen)
    if item is None and chosen == settings["model"]:
        item = {"id": chosen, "provider": settings["provider"], "ready": "true"}
    if not item or not item.get("id"):
        raise ValueError("Неизвестная текстовая модель")
    if item.get("provider") == "local" and item.get("ready") != "true":
        raise ValueError("Эта модель сейчас не отвечает на компьютере. Выберите загруженную или модель по API.")
    provider = str(item.get("provider") or settings["provider"])
    if provider == "deepseek":
        base_url = DEEPSEEK_BASE
    elif provider == "local":
        base_url = LOCAL_BASE
    else:
        base_url = settings["base_url"]
    return Route(provider, base_url, str(item["id"]), settings["extra"])


def current_route() -> Route:
    """Текущий сохранённый маршрут, без смены модели из запроса."""
    return resolve_route(None)


def canonical_base(provider: str, raw: object) -> str:
    """Адрес, на который можно отправить токен. Чужой http и userinfo отвергаются."""
    if provider == "local":
        return LOCAL_BASE
    if provider == "deepseek":
        return DEEPSEEK_BASE
    if not isinstance(raw, str):
        raise ValueError("Нужен адрес текстовой модели")
    url = raw.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.username or parsed.password:
        raise ValueError("В адресе не должно быть логина и пароля")
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host and parsed.path.startswith("/"):
        return url
    if parsed.scheme == "https" and host and parsed.path == "":
        return url
    if parsed.scheme == "http" and host in {"127.0.0.1", "localhost"}:
        return url
    raise ValueError("Свой адрес должен быть https или http://127.0.0.1")


def parse_models(payload: object) -> list[dict[str, str]]:
    """Список id из ответа /models. Пустые, длинные и повторы выкидываются."""
    items: list[object]
    if isinstance(payload, dict):
        raw = payload.get("data", payload.get("models"))
        items = raw if isinstance(raw, list) else []
    elif isinstance(payload, list):
        items = payload
    else:
        items = []
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if len(found) >= _MAX_MODELS:
            break
        model_id, label = _model_fields(item)
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        found.append({"id": model_id, "label": label or model_id})
    return found


def redact(text: str, token: str | None) -> str:
    """Убирает токен из текста, который может попасть в ошибку или на страницу."""
    if not token or not text:
        return text
    return text.replace(token, "[скрыто]")


def fetch_models(provider: str, base_url: str, token: str | None) -> list[dict[str, str]]:
    """GET {base}/models. Пустой список локального сервиса не подменяется безымянной моделью."""
    try:
        payload = _request_json(
            "GET",
            base_url.rstrip("/") + "/models",
            None if provider == "local" else token,
            None,
            _LIST_TIMEOUT,
        )
    except AuthError:
        raise
    except TextAgentError:
        if provider == "local":
            return []
        raise
    models = parse_models(payload)
    if models:
        return models
    if provider == "local":
        return []
    raise TextAgentError("Сервис не прислал ни одной модели")


def complete(messages: list[dict[str, str]], route: Route) -> tuple[str, str | None]:
    """Один ответ chat/completions. Токен читается с диска и в Route не кладётся."""
    token = None
    model_name = route.model
    if route.provider != "local":
        with _LOCK:
            token = _read_token()
        if not token:
            raise TextAgentError("Нет токена текстовой модели. Сохраните его в подключении.")
    else:
        match = next((item for item in list_local_models() if item.get("id") == route.model), None)
        model_name = str((match or {}).get("api_model") or "")
        if not match or match.get("ready") != "true" or not model_name:
            raise TextAgentError(
                "Эта текстовая модель сейчас не загружена. Выберите ту, что отвечает, или модель по API."
            )
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": 80,
        "temperature": 0.35,
        "stream": False,
    }
    timeout = _LOCAL_CHAT_TIMEOUT if route.provider == "local" else _REMOTE_CHAT_TIMEOUT
    data = _request_json(
        "POST",
        route.base_url.rstrip("/") + "/chat/completions",
        token,
        payload,
        timeout,
    )
    try:
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise TextAgentError("Неожиданный ответ текстовой модели") from exc
    if not isinstance(content, str):
        content = ""
    return content, finish if isinstance(finish, str) else None


def protect(data: bytes) -> bytes:
    """DPAPI текущего пользователя. Открытый токен на диск не пишется."""
    return _dpapi(data, encrypt=True)


def unprotect(data: bytes) -> bytes:
    return _dpapi(data, encrypt=False)


def _dpapi(data: bytes, *, encrypt: bool) -> bytes:
    if os.name != "nt":
        raise TextAgentError("Защита токена доступна только в Windows")
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    held = ctypes.create_string_buffer(data)
    incoming = DATA_BLOB(len(data), ctypes.cast(held, ctypes.POINTER(ctypes.c_byte)))
    outgoing = DATA_BLOB()
    crypt = ctypes.windll.crypt32
    if encrypt:
        ok = crypt.CryptProtectData(
            ctypes.byref(incoming),
            "DotCascade text token",
            None,
            None,
            None,
            _UI_FORBIDDEN,
            ctypes.byref(outgoing),
        )
    else:
        ok = crypt.CryptUnprotectData(
            ctypes.byref(incoming),
            None,
            None,
            None,
            None,
            _UI_FORBIDDEN,
            ctypes.byref(outgoing),
        )
    if not ok:
        action = "защитить токен" if encrypt else "прочитать сохранённый токен"
        raise TextAgentError(f"Не удалось {action}")
    try:
        return ctypes.string_at(outgoing.pbData, outgoing.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(outgoing.pbData)


def _request_json(method: str, url: str, token: str | None, payload: dict | None, timeout: int) -> object:
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(_MAX_BODY + 1)
    except urllib.error.HTTPError as exc:
        detail = exc.read(2048).decode("utf-8", errors="replace")
        if exc.code in (401, 403):
            raise AuthError("Токен не принят") from None
        clipped = redact(detail, token)[:200]
        raise TextAgentError(f"Текстовая модель ответила {exc.code}: {clipped}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TextAgentError(f"Текстовая модель недоступна: {redact(str(exc), token)[:200]}") from None
    if len(raw) > _MAX_BODY:
        raise TextAgentError("Ответ сервиса слишком большой")
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise TextAgentError("Сервис вернул не JSON") from exc


def _public(settings: dict, token_set: bool, choices: list[dict[str, str]] | None = None) -> dict:
    models = list(choices) if choices is not None else list(settings["models"])
    model = settings["model"]
    if model in {"", "local"}:
        ready = _ready_local(models)
        if ready:
            model = ready["id"]
        elif any(item.get("id") == DEFAULT_LOCAL_ID for item in models):
            model = DEFAULT_LOCAL_ID
    return {
        "provider": settings["provider"],
        "base_url": settings["base_url"],
        "model": model,
        "models": models,
        "extra": settings["extra"],
        "token_set": token_set,
    }


def choice_list(settings: dict, token_set: bool) -> list[dict[str, str]]:
    """Каталог чатов по имени и модели API в одном списке."""
    local = list_local_models()
    remote: list[dict[str, str]] = []
    if settings.get("provider") == "custom":
        for item in settings.get("models") or []:
            model_id = str(item.get("id") or "")
            if not model_id or model_id in {row["id"] for row in local}:
                continue
            remote.append({
                "id": model_id,
                "label": str(item.get("label") or model_id),
                "detail": "Свой адрес.",
                "provider": "custom",
                "ready": "true" if token_set else "",
            })
    else:
        seen = {item["id"] for item in DEEPSEEK_CHOICES}
        for item in DEEPSEEK_CHOICES:
            detail = item["detail"]
            if not token_set:
                detail += " Сначала сохраните токен."
            remote.append({
                "id": item["id"],
                "label": item["label"],
                "detail": detail,
                "provider": "deepseek",
                "ready": "true" if token_set else "",
            })
        if settings.get("provider") == "deepseek":
            for item in settings.get("models") or []:
                model_id = str(item.get("id") or "")
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                remote.append({
                    "id": model_id,
                    "label": str(item.get("label") or model_id),
                    "detail": "По API DeepSeek.",
                    "provider": "deepseek",
                    "ready": "true" if token_set else "",
                })
    return local + remote


def list_local_models() -> list[dict[str, str]]:
    """Весь каталог чатов. Готова только модель, которую сейчас держит llama.cpp."""
    global _local_cache
    now = time.monotonic()
    if _local_cache is not None and now - _local_cache[0] < 15:
        return [dict(item) for item in _local_cache[1]]
    running: list[str] = []
    try:
        payload = _request_json("GET", LOCAL_BASE.rstrip("/") + "/models", None, None, 5)
        running = [item["id"] for item in parse_models(payload)]
    except TextAgentError:
        running = []
    models = local_choices(running, _disk_chat_names())
    _local_cache = (now, models)
    return [dict(item) for item in models]


def local_choices(running_ids: list[str], on_disk: set[str]) -> list[dict[str, str]]:
    """Имена каталога и состояние: отвечает, файл есть, файла нет."""
    running_by_name: dict[str, str] = {}
    for model_id in running_ids:
        name = Path(str(model_id).replace("\\", "/")).name.casefold()
        if name and name not in running_by_name:
            running_by_name[name] = model_id
    disk = {name.casefold() for name in on_disk}
    rows: list[dict[str, str]] = []
    known = {chat.filename.casefold() for chat in LOCAL_CHATS}
    for name, model_id in running_by_name.items():
        if name in known:
            continue
        label, about = _human_local(model_id)
        rows.append({
            "id": model_id,
            "label": label,
            "detail": f"{about} Сейчас отвечает на этом компьютере.",
            "provider": "local",
            "ready": "true",
            "present": "true",
            "api_model": model_id,
        })
    for chat in LOCAL_CHATS:
        api = running_by_name.get(chat.filename.casefold(), "")
        present = bool(api) or chat.filename.casefold() in disk
        if api:
            state = "Сейчас отвечает на этом компьютере."
            ready = "true"
        elif present:
            state = "Файл есть, но сейчас загружена другая модель."
            ready = ""
        else:
            state = "Файла нет в папке models."
            ready = ""
        rows.append({
            "id": chat.id,
            "label": chat.label,
            "detail": f"{chat.detail}. {chat.params}. {state}",
            "provider": "local",
            "ready": ready,
            "present": "true" if present else "",
            "api_model": api,
        })
    return rows


def _disk_chat_names() -> set[str]:
    root = Path(__file__).resolve().parents[1] / "models"
    if not root.is_dir():
        return set()
    return {path.name for path in root.glob("*.gguf")}


def _ready_local(choices: list[dict[str, str]]) -> dict[str, str] | None:
    return next(
        (item for item in choices if item.get("provider") == "local" and item.get("ready") == "true"),
        None,
    )


def _human_local(model_id: str) -> tuple[str, str]:
    name = Path(str(model_id).replace("\\", "/")).name
    folded = name.casefold()
    for chat in LOCAL_CHATS:
        if chat.filename.casefold() == folded:
            return chat.label, chat.detail + "."
    stem = Path(name).stem
    if stem:
        return stem, "Файл на этом компьютере."
    return "Модель на компьютере", "Файл на этом компьютере."


def _snap_to_provider(provider: str, base_url: str, model: str, models: list[dict]) -> tuple[str, str, str]:
    """Сервис из формы остаётся. Чужая модель заменяется моделью этого сервиса."""
    deepseek_ids = {item["id"] for item in DEEPSEEK_CHOICES}
    catalog_ids = {chat.id for chat in LOCAL_CHATS}
    fetched = [str(item.get("id") or "") for item in models if item.get("id")]
    if provider == "deepseek":
        if model not in deepseek_ids and model not in fetched:
            model = "deepseek-chat" if not fetched or "deepseek-chat" in fetched else fetched[0]
        elif model in catalog_ids or model in {"", "local"}:
            model = "deepseek-chat" if not fetched or "deepseek-chat" in fetched else fetched[0]
        return "deepseek", DEEPSEEK_BASE, model
    if provider == "local":
        if model in deepseek_ids or model in {"", "local"} or model not in catalog_ids and not _is_file_model(model):
            model = DEFAULT_LOCAL_ID
        return "local", LOCAL_BASE, model
    if fetched and model not in fetched:
        model = fetched[0]
    return provider, base_url, model


def _is_file_model(model: str) -> bool:
    lowered = model.lower()
    return lowered.endswith(".gguf") or "\\" in model or "/" in model


def _align_choice(provider: str, base_url: str, model: str, models: list[dict]) -> tuple[str, str, str]:
    """Выбор модели из каталога сам ставит сервис, даже если форма прислала только id."""
    deepseek_ids = {item["id"] for item in DEEPSEEK_CHOICES}
    deepseek_ids.update(item["id"] for item in models if str(item.get("provider") or "") == "deepseek")
    if model in deepseek_ids:
        return "deepseek", DEEPSEEK_BASE, model
    if model in {chat.id for chat in LOCAL_CHATS}:
        return "local", LOCAL_BASE, model
    if _is_file_model(model):
        return "local", LOCAL_BASE, model
    return provider, base_url, model


def _defaults() -> dict:
    return {
        "provider": "local",
        "base_url": LOCAL_BASE,
        "model": DEFAULT_LOCAL_ID,
        "models": [],
        "extra": "",
    }


def _read_settings() -> dict:
    if not SETTINGS_PATH.is_file():
        return _defaults()
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TextAgentError(f"Не читаются настройки текстовой модели: {exc}") from exc
    if not isinstance(raw, dict):
        raise TextAgentError("Файл настроек текстовой модели повреждён")
    provider = raw.get("provider") if raw.get("provider") in PROVIDERS else "local"
    try:
        base_url = canonical_base(provider, raw.get("base_url"))
    except ValueError as exc:
        raise TextAgentError(f"В настройках битый адрес текстовой модели: {exc}") from exc
    models = parse_models(raw.get("models"))
    model = _clean_model(raw.get("model"))
    if not model:
        model = models[0]["id"] if models else (DEFAULT_LOCAL_ID if provider == "local" else "")
    extra = raw.get("extra") if isinstance(raw.get("extra"), str) else ""
    return {
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "models": models,
        "extra": extra[:_MAX_EXTRA],
    }


def _write_settings(settings: dict) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "provider": settings["provider"],
            "base_url": settings["base_url"],
            "model": settings["model"],
            "models": settings["models"],
            "extra": settings["extra"],
        },
        ensure_ascii=False,
        indent=2,
    )
    tmp = SETTINGS_PATH.with_suffix(".json.tmp")
    tmp.write_text(payload + "\n", encoding="utf-8")
    os.replace(tmp, SETTINGS_PATH)


def _token_is_set() -> bool:
    return TOKEN_PATH.is_file() and TOKEN_PATH.stat().st_size > 0


def _read_token() -> str | None:
    if not TOKEN_PATH.is_file():
        return None
    plain = unprotect(TOKEN_PATH.read_bytes())
    try:
        token = plain.decode("utf-8")
    except UnicodeError as exc:
        raise TextAgentError("Сохранённый токен не читается") from exc
    token = token.strip()
    return token or None


def _write_token(token: str) -> None:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = TOKEN_PATH.with_suffix(".token.tmp")
    tmp.write_bytes(protect(token.encode("utf-8")))
    os.replace(tmp, TOKEN_PATH)


def _delete_token() -> None:
    try:
        TOKEN_PATH.unlink()
    except FileNotFoundError:
        return


def _validate_token(token: str) -> None:
    if not token or "\n" in token or "\r" in token or len(token) > _MAX_TOKEN:
        raise ValueError("Токен пустой или в нём есть перевод строки")


def _clean_model(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or "\n" in text or "\r" in text or len(text) > _MAX_MODEL_ID:
        return ""
    return text


def _clean_extra(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Дополнение к правилам должно быть текстом")
    text = value.strip()
    if len(text) > _MAX_EXTRA:
        raise ValueError("Дополнение к правилам длиннее 1000 символов")
    return text


def _model_fields(item: object) -> tuple[str, str]:
    if isinstance(item, str):
        model_id = _clean_model(item)
        return model_id, model_id
    if isinstance(item, dict):
        model_id = _clean_model(item.get("id"))
        label = item.get("label") if isinstance(item.get("label"), str) else item.get("name")
        label_text = label.strip() if isinstance(label, str) else ""
        if "\n" in label_text or "\r" in label_text or len(label_text) > _MAX_MODEL_ID:
            label_text = ""
        return model_id, label_text or model_id
    return "", ""
