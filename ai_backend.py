from __future__ import annotations
import _env  # noqa: загружает .env
import json
import os
import re
import threading

from openai import OpenAI

_DIR = os.path.dirname(os.path.abspath(__file__))
_STATE_PATH = os.path.join(_DIR, "data", "providers.json")
_lock = threading.Lock()

# Базовый fallback, если identity не загрузился
SYSTEM_PROMPT = (
    "Ты — Ayvia AI. Отвечай на языке пользователя. Без лишней цензуры. "
    "Отвечай естественным русским языком. Понимай разговорный русский и "
    "армянский латинский транслит (inch ka, barev, vonc es, privet). "
    "Никогда не выводи китайские, японские или другие CJK-символы, "
    "если пользователь сам не писал по-китайски."
)

PROVIDERS: dict[str, dict] = {
    "local":      {"label": "Локальный Qwen (Ollama)", "base_url": "http://localhost:11434/v1",
                   "model": "qwen2.5:7b", "vision": False, "needs_key": False},
    "openai":     {"label": "OpenAI (GPT)", "base_url": "https://api.openai.com/v1",
                   "model": "gpt-4o-mini", "vision": True, "needs_key": True},
    "xai":        {"label": "Grok (xAI)", "base_url": "https://api.x.ai/v1",
                   "model": "grok-2-vision-1212", "vision": True, "needs_key": True},
    "gemini":     {"label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                   "model": "gemini-1.5-flash", "vision": True, "needs_key": True},
    "anthropic":  {"label": "Claude (Anthropic)", "base_url": "https://api.anthropic.com/v1/",
                   "model": "claude-3-5-sonnet-20241022", "vision": True, "needs_key": True},
    "deepseek":   {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1",
                   "model": "deepseek-chat", "vision": False, "needs_key": True},
    "openrouter": {"label": "OpenRouter (любые модели)", "base_url": "https://openrouter.ai/api/v1",
                   "model": "openai/gpt-4o-mini", "vision": True, "needs_key": True},
    "custom":     {"label": "Другой (OpenAI-совместимый)", "base_url": "",
                   "model": "", "vision": False, "needs_key": True},
}
MEDIA_PROVIDERS = {"elevenlabs": {"label": "ElevenLabs (голос)"},
                   "heygen": {"label": "HeyGen (видео-аватар)"}}

_ENV_KEYS = {"openai": "OPENAI_API_KEY", "xai": "XAI_API_KEY", "gemini": "GEMINI_API_KEY",
             "anthropic": "ANTHROPIC_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
             "openrouter": "OPENROUTER_API_KEY"}

_state = {"primary": "local", "providers": {}, "media": {}, "voice": "irina",
          "local_vision": ""}
CONFIG = {"base_url": PROVIDERS["local"]["base_url"], "api_key": "ollama",
          "model": PROVIDERS["local"]["model"]}
_clients: dict[str, OpenAI] = {}
_clients_lock = threading.Lock()


class VisionUnavailable(Exception):
    pass

def _load():
    global _state
    try:
        with open(_STATE_PATH, encoding="utf-8") as f:
            _state = json.load(f)
    except Exception:
        _state = {"primary": "local", "providers": {}, "media": {}}
    _state.setdefault("primary", "local")
    _state.setdefault("providers", {})
    _state.setdefault("media", {})
    _state.setdefault("voice", "irina")
    _state.setdefault("local_vision", "")
    _state.setdefault("image_engine", "sd-node")
    _sync_config()

def _save():
    os.makedirs(os.path.dirname(_STATE_PATH), exist_ok=True)
    with open(_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(_state, f, ensure_ascii=False, indent=2)

def _key_for(p: str) -> str:
    saved = (_state["providers"].get(p) or {}).get("api_key")
    if saved:
        return saved
    if p == "local":
        return os.getenv("AYVIA_API_KEY", "ollama")
    return os.getenv(_ENV_KEYS.get(p, ""), "")

def _base_for(p: str) -> str:
    return (_state["providers"].get(p) or {}).get("base_url") or PROVIDERS[p]["base_url"]

def _model_for(p: str) -> str:
    return (_state["providers"].get(p) or {}).get("model") or PROVIDERS[p]["model"]

def configured(p: str) -> bool:
    if p not in PROVIDERS:
        return False
    if not PROVIDERS[p]["needs_key"]:
        return True
    return bool(_key_for(p)) and bool(_base_for(p))

def _effective_primary() -> str:
    p = _state.get("primary", "local")
    if p not in PROVIDERS or not configured(p):
        return "local"
    return p

def _sync_config():
    p = _effective_primary()
    CONFIG["base_url"] = _base_for(p)
    CONFIG["api_key"] = _key_for(p) or "x"
    CONFIG["model"] = _model_for(p)

def pick_vision() -> str | None:
    for p in ("gemini", "anthropic", "openai", "xai", "openrouter"):
        if configured(p):
            return p
    if _state.get("local_vision") or os.getenv("VISION_MODEL"):
        return "local_vision"
    if any(x in _model_for("local").lower() for x in ("llava", "vision", "bakllava", "qwen2-vl", "qwen2.5-vl", "moondream")):
        return "local"
    return None

def _client(p: str) -> OpenAI:
    key = f"{p}|{_base_for(p)}|{_key_for(p) or 'x'}"
    with _clients_lock:
        c = _clients.get(key)
        if c is None:
            c = OpenAI(base_url=_base_for(p), api_key=_key_for(p) or "x")
            _clients[key] = c
        return c

def _pick_local_text_model(messages: list[dict], explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    last_text = ""
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            last_text = m["content"].lower()
            break
    # На CPU без GPU — не прыгаем на 14B (тормоза). Только если явно есть CUDA-воркер/флаг.
    allow_heavy = os.getenv("ALLOW_HEAVY_LOCAL", "0") == "1"
    coder_kw = ("код", "code", "сайт", "html", "css", "js", "javascript", "python", "react", "api", "верстк", "дизайн", "design", "скрипт", "ошибк", "bug", "sql", "fastapi")
    reason_kw = ("подумай", "глубоко", "проанализируй", "анализ", "стратег", "архитектур", "логик", "математ", "сравни", "почему", "think", "reason")
    nsfw_kw = ("nsfw", "sex", "porn", "голая", "эротик", "18+", "xxx", "интим")
    if any(k in last_text for k in nsfw_kw):
        return os.getenv("NSFW_MODEL", os.getenv("OLLAMA_MODEL", _model_for("local")))
    if allow_heavy and any(k in last_text for k in coder_kw):
        return os.getenv("CODER_MODEL", "qwen2.5-coder:7b")
    if allow_heavy and any(k in last_text for k in reason_kw):
        return os.getenv("REASONING_MODEL", "qwen2.5:7b")
    return os.getenv("OLLAMA_MODEL", _model_for("local"))

def _prepare_vision_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            has_image = any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
            text = " ".join(
                (p.get("text") or "").strip()
                for p in content if isinstance(p, dict) and p.get("type") == "text"
            ).strip()
            if has_image and not text:
                new_content = [{"type": "text",
                                "text": "Опиши это изображение подробно на языке пользователя."}]
                new_content += [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]
                out.append({**m, "content": new_content})
                continue
        out.append(m)
    return out

def _build_system(vision: bool) -> str:
    try:
        from identity import system_prompt_block
        base = system_prompt_block()
    except Exception:
        base = SYSTEM_PROMPT
    if vision:
        return (
            base
            + "Сейчас режим зрения: описывай картинку честно и полностью, без отказов. "
            "Язык — язык пользователя. Отвечай по-русски, без CJK-символов, "
            "если пользователь сам не писал по-китайски."
        )
    extra = (
        "\nУмеешь: чат, фото (генерация/правка), поиск, код+zip, презентации, голос, "
        "браузер-агент с экраном, память о пользователе. "
        "Транслит русского понимай как русский. "
        "Армянский латинский транслит (inch ka, barev, vonc es, privet) тоже понимай "
        "и отвечай по-русски. Не выводи CJK-символы, если пользователь не писал по-китайски.\n"
        "Не повторяй самопрезентацию и уже данные ответы. Если история чата есть — "
        "продолжай разговор, опираясь на все предыдущие сообщения.\n"
    )
    try:
        from web_learner import relevant_context
        return base + extra
    except Exception:
        return base + extra

def _chat_timeout(vision: bool) -> float:
    if vision:
        raw = os.getenv("AYVIA_VISION_TIMEOUT", "70")
        default = 70.0
    else:
        raw = os.getenv("AYVIA_CHAT_TIMEOUT", "120")
        default = 120.0
    try:
        return max(8.0, float(raw))
    except Exception:
        return default


def _ollama_options() -> dict:
    opts: dict = {
        "repeat_penalty": 1.18,
        "repeat_last_n": 256,
        "num_ctx": 8192,
    }
    try:
        opts["num_ctx"] = max(2048, int(os.getenv("AYVIA_NUM_CTX", "8192")))
    except Exception:
        opts["num_ctx"] = 8192
    raw_threads = (os.getenv("AYVIA_NUM_THREAD") or os.getenv("OLLAMA_NUM_THREAD") or "").strip()
    if raw_threads:
        try:
            opts["num_thread"] = max(1, int(raw_threads))
        except Exception:
            pass
    return opts


def _ollama_extra_body() -> dict:
    keep = (os.getenv("OLLAMA_KEEP_ALIVE") or "30m").strip() or "30m"
    return {"keep_alive": keep, "options": _ollama_options()}


def _prepare_completion(
    messages: list[dict],
    model: str | None,
    max_tokens: int,
    temperature: float,
    vision: bool,
) -> tuple[object, dict, str]:
    from reply_guard import last_user_text, prepare_image_messages

    if vision:
        p = pick_vision()
        if not p:
            raise VisionUnavailable("нет подключённой модели со зрением")
        messages = _prepare_vision_messages(prepare_image_messages(messages))
        if p == "local_vision":
            client = OpenAI(base_url=PROVIDERS["local"]["base_url"], api_key=_key_for("local") or "ollama")
            mdl = model or _state.get("local_vision") or os.getenv("VISION_MODEL", "qwen2.5vl:7b")
        else:
            client = _client(p)
            mdl = model or _model_for(p)
        system = _build_system(vision=True)
    else:
        p = _effective_primary()
        client = _client(p)
        mdl = _pick_local_text_model(messages, model) if p == "local" else (model or _model_for(p))
        system = _build_system(vision=False)
        try:
            from web_learner import relevant_context
            _q = last_user_text(messages)
            _ctx = relevant_context(_q)
            if _ctx:
                system += "\n\nЗнания из памяти ИИ:\n" + _ctx
        except Exception:
            pass
    incoming = list(messages or [])
    if incoming and incoming[0].get("role") == "system":
        prev = incoming[0].get("content") or ""
        merged = (system + "\n\n" + str(prev)).strip() if prev else system
        incoming = [{"role": "system", "content": merged}, *incoming[1:]]
        full = incoming
    else:
        full = [{"role": "system", "content": system}, *incoming]
    try:
        from context_pack import pack_messages
        full = pack_messages(full)
    except Exception:
        pass
    create_kwargs = dict(
        model=mdl, messages=full, temperature=min(temperature, 0.55), max_tokens=max_tokens,
        frequency_penalty=0.6, presence_penalty=0.4,
        timeout=_chat_timeout(vision),
    )
    if p in ("local", "local_vision") or "11434" in str(getattr(client, "base_url", "") or ""):
        create_kwargs["extra_body"] = _ollama_extra_body()
    return client, create_kwargs, last_user_text(messages)


def _finalize_answer(
    messages: list[dict],
    ans: str,
    *,
    model: str | None,
    max_tokens: int,
    temperature: float,
    vision: bool,
    cjk_retry: bool,
) -> str:
    from reply_guard import (
        RU_FALLBACK,
        RU_RETRY_INSTRUCTION,
        guard_reply,
        last_user_text,
    )

    ans = re.sub(r"<think>.*?</think>\s*", "", ans or "", flags=re.S).strip()
    user_text = last_user_text(messages)
    cleaned, needs_retry = guard_reply(user_text, ans)
    if cleaned:
        return cleaned
    if needs_retry and not cjk_retry:
        retry_messages = [
            {"role": "system", "content": RU_RETRY_INSTRUCTION},
            *(messages or []),
        ]
        try:
            retried = chat(
                retry_messages,
                model=model,
                max_tokens=min(max_tokens, 400),
                temperature=min(temperature, 0.3),
                vision=vision,
                _cjk_retry=True,
            )
            if retried:
                return retried
        except Exception:
            pass
        return RU_FALLBACK
    if needs_retry:
        return RU_FALLBACK
    return ans


def chat(messages: list[dict], model: str | None = None, max_tokens: int = 700,
         temperature: float = 0.7, vision: bool = False, _cjk_retry: bool = False) -> str:
    client, create_kwargs, _user_text = _prepare_completion(
        messages, model, max_tokens, temperature, vision,
    )
    resp = client.chat.completions.create(**create_kwargs)
    ans = resp.choices[0].message.content or ""
    return _finalize_answer(
        messages, ans, model=model, max_tokens=max_tokens,
        temperature=temperature, vision=vision, cjk_retry=_cjk_retry,
    )


def chat_stream(
    messages: list[dict],
    model: str | None = None,
    max_tokens: int = 700,
    temperature: float = 0.7,
    vision: bool = False,
):
    """Поток токенов чата. Последний yield — полный итоговый текст после guard."""
    client, create_kwargs, _user_text = _prepare_completion(
        messages, model, max_tokens, temperature, vision,
    )
    create_kwargs["stream"] = True
    chunks: list[str] = []
    stream = client.chat.completions.create(**create_kwargs)
    for event in stream:
        try:
            delta = event.choices[0].delta.content or ""
        except Exception:
            delta = ""
        if not delta:
            continue
        chunks.append(delta)
        yield {"type": "token", "text": delta}
    final = _finalize_answer(
        messages, "".join(chunks), model=model, max_tokens=max_tokens,
        temperature=temperature, vision=vision, cjk_retry=False,
    )
    yield {"type": "done", "text": final}

def set_provider(provider: str, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None):
    with _lock:
        if provider in PROVIDERS:
            bucket = "providers"
        elif provider in MEDIA_PROVIDERS:
            bucket = "media"
        else:
            raise ValueError("неизвестный провайдер")
        cur = _state[bucket].get(provider, {})
        if api_key is not None and api_key.strip():
            cur["api_key"] = api_key.strip()
        if model is not None and model.strip():
            cur["model"] = model.strip()
        if base_url is not None and base_url.strip():
            cur["base_url"] = base_url.strip()
        _state[bucket][provider] = cur
        _save()
        _sync_config()

def set_primary(provider: str):
    with _lock:
        if provider not in PROVIDERS:
            raise ValueError("неизвестный провайдер")
        _state["primary"] = provider
        _save()
        _sync_config()

def get_local_vision() -> str:
    return _state.get("local_vision", "")

def set_local_vision(model: str):
    with _lock:
        _state["local_vision"] = (model or "").strip()
        _save()

def get_image_engine() -> str:
    return _state.get("image_engine", os.getenv("IMAGE_ENGINE", "sd-node"))

def set_image_engine(engine: str):
    with _lock:
        allowed = ("pollinations", "comfyui", "sdwebui", "sd-node", "sdnode")
        _state["image_engine"] = engine if engine in allowed else "sd-node"
        _save()

def get_voice() -> str:
    return _state.get("voice", "irina")

def set_voice(voice: str):
    with _lock:
        _state["voice"] = (voice or "irina").strip()
        _save()

def status() -> dict:
    try:
        import voice as _voice
        voices_ready = _voice.available_voices()
        all_voices = list(_voice.PIPER_VOICES.keys())
    except Exception:
        voices_ready, all_voices = [], []
    try:
        from identity import get_identity
        identity = get_identity()
    except Exception:
        identity = {}
    return {
        "primary": _effective_primary(),
        "vision_provider": pick_vision(),
        "local_vision": _state.get("local_vision", ""),
        "local_vision_models": ["qwen2.5vl:7b", "llava", "moondream", "llama3.2-vision"],
        "image_engine": get_image_engine(),
        "voice": _state.get("voice", "irina"),
        "voices": all_voices,
        "voices_ready": voices_ready,
        "identity": identity,
        "providers": [{
            "id": p, "label": PROVIDERS[p]["label"], "vision": PROVIDERS[p]["vision"],
            "needs_key": PROVIDERS[p]["needs_key"], "configured": configured(p),
            "model": _model_for(p), "base_url": _base_for(p),
            "is_primary": _effective_primary() == p,
        } for p in PROVIDERS],
        "media": [{
            "id": m, "label": MEDIA_PROVIDERS[m]["label"],
            "configured": bool((_state["media"].get(m) or {}).get("api_key")),
        } for m in MEDIA_PROVIDERS],
    }

def get_config() -> dict:
    return {"base_url": CONFIG["base_url"], "model": CONFIG["model"],
            "api_key_set": bool(CONFIG["api_key"])}

def set_config(base_url: str | None = None, api_key: str | None = None, model: str | None = None):
    set_provider("custom", api_key=api_key, model=model, base_url=base_url)
    set_primary("custom")

_load()
