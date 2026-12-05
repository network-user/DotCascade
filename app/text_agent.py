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

LOCAL_BASE = os.environ.get("DOTCASCADE_TEXT_BASE", "http://127.0.0.1:8092/v1")
DEFAULT_API_MODEL = "deepseek-v4-flash"
PROVIDERS = ("local", "api")
_DROPPED_BASES = (
    "https://api.deepseek.com/v1",
)
_API_NEEDS = "Для текста по API нужны адрес и токен."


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
        "Тяжёлая: для машины с большим запасом памяти",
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
# Локальная модель на CPU отвечает дольше, чем на видеокарте. Ход ждёт текст целиком.
_LOCAL_CHAT_TIMEOUT = 900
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
    """Пишет адрес, токен и выбранную модель. Токен сохраняется после удачного списка."""
    if not isinstance(data, dict):
        raise ValueError("Нужен JSON-объект настроек текстовой модели")
    with _LOCK:
        current = _read_settings()
        provider_explicit = "provider" in data
        provider = _normalize_provider(data["provider"] if provider_explicit else current["provider"])
        if "base_url" in data:
            base_url = _stored_base(data.get("base_url"))
        else:
            base_url = current["base_url"]
        extra = _clean_extra(data.get("extra", current["extra"]))
        model_sent = _clean_model(data.get("model")) if "model" in data else ""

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
        # Пустой адрес не стирает уже загруженный список. Другой адрес — стирает, пока его не обновят.
        models = [] if base_url != current["base_url"] else list(current["models"])
        if refresh:
            if not base_url:
                raise ValueError(_API_NEEDS)
            token = new_token
            if token is None and not clear_token:
                token = _read_token()
            if not token:
                raise ValueError(_API_NEEDS)
            models = fetch_models("api", base_url, token)

        provider, model = _decide_model(
            model_sent, provider, provider_explicit, refresh, current, models
        )
        if provider == "local":
            if model == "local":
                ready = _ready_local(list_local_models())
                if ready is None:
                    raise ValueError("На этом компьютере сейчас не отвечает ни одна текстовая модель.")
                model = ready["id"]
            picked = next((item for item in list_local_models() if item["id"] == model), None)
            if picked is None or picked.get("ready") != "true":
                raise ValueError(
                    "Эта модель сейчас не отвечает на компьютере. Выберите загруженную или модель по API."
                )
        elif not model:
            raise ValueError("Выберите текстовую модель по API.")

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
    """Модель звонка. Режим API без адреса или токена не подменяется моделью компьютера."""
    with _LOCK:
        settings = _read_settings()
        token_set = _token_is_set()
    choices = choice_list(settings, token_set)
    by_id = {item["id"]: item for item in choices}
    requested = _clean_model(model_id)
    explicit = bool(requested)
    if not requested:
        requested = settings["model"]
    if requested == "local" and settings["provider"] != "api":
        ready = _ready_local(choices)
        requested = ready["id"] if ready else ""
    item = by_id.get(requested) if requested else None
    api_ids = {str(row.get("id") or "") for row in settings.get("models") or []}
    use_api = (not explicit and settings["provider"] == "api") or (
        item is not None and item.get("provider") == "api"
    )
    if requested in api_ids and (item is None or item.get("provider") != "local"):
        use_api = True
    if explicit and item is not None and item.get("provider") == "local":
        use_api = False
    if use_api:
        if not settings["base_url"] or not token_set or item is None or item.get("provider") != "api":
            if not settings["base_url"] or not token_set:
                raise ValueError(_API_NEEDS)
            raise ValueError("Выберите текстовую модель по API.")
        return Route("api", settings["base_url"], str(item["id"]), settings["extra"])
    if item is None or item.get("provider") != "local" or not item.get("id"):
        raise ValueError("Неизвестная текстовая модель")
    if item.get("ready") != "true":
        raise ValueError(
            "Эта модель сейчас не отвечает на компьютере. Выберите загруженную или модель по API."
        )
    return Route("local", LOCAL_BASE, str(item["id"]), settings["extra"])


def current_route() -> Route:
    """Текущий сохранённый маршрут, без смены модели из запроса."""
    return resolve_route(None)


def canonical_base(provider: str, raw: object) -> str:
    """Адрес вызова. Локальная модель идёт на llama.cpp, остальное на сохранённый путь."""
    if provider == "local":
        return LOCAL_BASE
    return canonical_api_base(raw)


def _stored_base(raw: object) -> str:
    """Пустой адрес остаётся пустым. Старый подставленный хост тоже становится пустым."""
    if not isinstance(raw, str):
        raise ValueError("Нужен адрес текстовой модели")
    if not raw.strip() or _dropped_base(raw):
        return ""
    return canonical_api_base(raw)


def _dropped_base(raw: object) -> bool:
    """Старый фиксированный адрес читается как пустой. Свой путь пользователь пишет сам."""
    if not isinstance(raw, str):
        return False
    text = raw.strip().rstrip("/").lower()
    return bool(text) and text in _DROPPED_BASES


def canonical_api_base(raw: object) -> str:
    """Путь OpenAI-совместимого API. Чужой http и userinfo отвергаются."""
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


def complete(
    messages: list[dict[str, str]],
    route: Route,
    temperature: float = 0.35,
) -> tuple[str, str | None]:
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
        "temperature": temperature,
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
    if settings.get("provider") != "api" and model in {"", "local"}:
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
    """Каталог на компьютере и сохранённые id API. Без токена в списке только компьютер."""
    local = list_local_models()
    if not token_set:
        return local
    taken = {row["id"] for row in local}
    remote: list[dict[str, str]] = []
    detail = (
        "Список с сохранённого адреса."
        if settings.get("base_url")
        else "Сохранённый список. Адрес ещё не вписан."
    )
    for item in settings.get("models") or []:
        model_id = str(item.get("id") or "")
        if not model_id or model_id in taken:
            continue
        taken.add(model_id)
        remote.append({
            "id": model_id,
            "label": model_id,
            "detail": detail,
            "provider": "api",
            "ready": "true",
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


def _normalize_provider(value: object) -> str:
    if value in {"deepseek", "custom", "api"}:
        return "api"
    return "local"


def _is_local_id(model: str) -> bool:
    catalog = {chat.id for chat in LOCAL_CHATS}
    return model == "local" or model in catalog or _is_file_model(model)


def _decide_model(
    model_sent: str,
    provider: str,
    provider_explicit: bool,
    refresh: bool,
    current: dict,
    models: list[dict],
) -> tuple[str, str]:
    """Явный id остаётся. Загрузка списка без id берёт deepseek-v4-flash, затем другой deepseek."""
    fetched = [str(item.get("id") or "") for item in models if item.get("id")]
    fetched_set = set(fetched)
    if refresh:
        if model_sent and model_sent in fetched_set and not _is_local_id(model_sent):
            return "api", model_sent
        chosen = prefer_api_model(fetched)
        if not chosen:
            raise ValueError("Сервис не прислал ни одной модели")
        return "api", chosen
    if model_sent and not (provider_explicit and provider == "api" and _is_local_id(model_sent)):
        if _is_local_id(model_sent):
            return "local", DEFAULT_LOCAL_ID if model_sent == "local" else model_sent
        if model_sent in fetched_set:
            return "api", model_sent
        raise ValueError("Неизвестная текстовая модель")
    if provider_explicit and provider == "api":
        current_model = current["model"] if current.get("provider") == "api" else ""
        chosen = current_model if current_model in fetched_set else prefer_api_model(fetched)
        if not chosen:
            raise ValueError(_API_NEEDS)
        return "api", chosen
    if provider_explicit and provider == "local":
        current_model = current["model"] if current.get("provider") == "local" else ""
        if not current_model or current_model == "local" or not _is_local_id(current_model):
            current_model = DEFAULT_LOCAL_ID
        return "local", current_model
    kept = current["provider"] if current["provider"] in PROVIDERS else "local"
    model = current["model"] or (DEFAULT_LOCAL_ID if kept == "local" else "")
    return kept, model


def prefer_api_model(model_ids: list[str]) -> str:
    """Как в списке моделей: сначала deepseek-v4-flash, потом другой deepseek, иначе первая."""
    folded = {item.lower(): item for item in model_ids}
    for want in (DEFAULT_API_MODEL, "deepseek-chat"):
        found = folded.get(want)
        if found:
            return found
    for item in model_ids:
        if "deepseek" in item.lower():
            return item
    return model_ids[0] if model_ids else ""


def _is_file_model(model: str) -> bool:
    lowered = model.lower()
    return lowered.endswith(".gguf") or "\\" in model or "/" in model


def _defaults() -> dict:
    return {
        "provider": "local",
        "base_url": "",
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
    provider = _normalize_provider(raw.get("provider"))
    raw_base = raw.get("base_url", "")
    if not isinstance(raw_base, str):
        raw_base = ""
    dropped = _dropped_base(raw_base)
    try:
        base_url = "" if dropped else _stored_base(raw_base)
    except ValueError as exc:
        raise TextAgentError(f"В настройках битый адрес текстовой модели: {exc}") from exc
    # Старый подставленный адрес не тащит за собой свой список. Пустой адрес список не стирает.
    models = [] if dropped else parse_models(raw.get("models"))
    model = _clean_model(raw.get("model"))
    catalog = {chat.id for chat in LOCAL_CHATS}
    if provider != "api":
        if model == "local" or not model or (model not in catalog and not _is_file_model(model)):
            model = DEFAULT_LOCAL_ID
    elif not model and models:
        model = prefer_api_model([item["id"] for item in models])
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
