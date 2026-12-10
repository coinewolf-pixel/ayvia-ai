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

SYSTEM_PROMPT = (
    "Ты — Ayvia AI, дружелюбный и честный помощник. "
    "Отвечай СТРОГО на языке пользователя (русский, армянский или английский), "
    "понятно и по делу. Если чего-то не знаешь — так и скажи, не выдумывай."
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
    _state.setdefault("image_engine", "pollinations")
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
    if _state.get("local_vision"):
        return "local_vision"
    if any(x in _model_for("local").lower() for x in ("llava", "vision", "bakllava", "qwen2-vl", "qwen2.5-vl", "moondream")):
        return "local"
    return None

def _client(p: str) -> OpenAI:
    return OpenAI(base_url=_base_for(p), api_key=_key_for(p) or "x")

def _pick_local_text_model(messages: list[dict], explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    last_text = ""
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            last_text = m["content"].lower()
            break
    coder_kw = ("код", "code", "сайт", "html", "css", "js", "javascript", "python", "react", "api", "верстк", "дизайн", "design", "скрипт", "ошибк", "bug", "sql", "fastapi")
    reason_kw = ("подумай", "глубоко", "проанализируй", "анализ", "стратег", "архитектур", "логик", "математ", "сравни", "почему", "think", "reason")
    if any(k in last_text for k in coder_kw):
        return os.getenv("CODER_MODEL", "qwen2.5-coder:14b")
    if any(k in last_text for k in reason_kw):
        return os.getenv("REASONING_MODEL", "deepseek-r1:14b")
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
                                "text": "Опиши это изображение подробно и понятно на русском языке "
                                        "(или на армянском, если так привычнее пользователю)."}]
                new_content += [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]
                out.append({**m, "content": new_content})
                continue
        out.append(m)
    return out

def chat(messages: list[dict], model: str | None = None, max_tokens: int = 2000,
         temperature: float = 0.7, vision: bool = False) -> str:
    if vision:
        p = pick_vision()
        if not p:
            raise VisionUnavailable("нет подключённой модели со зрением")
        messages = _prepare_vision_messages(messages)
        if p == "local_vision":
            client = OpenAI(base_url=PROVIDERS["local"]["base_url"], api_key=_key_for("local") or "ollama")
            mdl = model or _state.get("local_vision")
        else:
            client = _client(p)
            mdl = model or _model_for(p)
        system = (
            "Ты — Ayvia AI. Отвечай на языке пользователя; если текста от пользователя нет — "
            "отвечай ПО-РУССКИ (а если пользователь пишет по-армянски — по-армянски). "
            "Никогда не отвечай по-английски, если об этом не просили. "
            "Описывай изображение понятно и по делу: что на нём, объекты, текст, цвета, обстановка. "
            "Если чего-то не видно — так и скажи."
        )
    else:
        p = _effective_primary()
        client = _client(p)
        mdl = _pick_local_text_model(messages, model) if p == "local" else (model or _model_for(p))
        system = (
            "Ты — Ayvia AI, опытный и честный помощник (разработка, дизайн, тексты, анализ). "
            "Отвечай понятно и по делу; если чего-то не знаешь — скажи прямо, не выдумывай.\n"
            "ВАЖНО про язык: пользователь часто пишет по-русски ЛАТИНИЦЕЙ с опечатками (транслит). "
            "Понимай это как русский и отвечай ПО-РУССКИ. Никогда не принимай транслит за английские слова. "
            "Примеры: «chto mojes delat» = «что ты умеешь», «sdelay foto» = «сделай фото», "
            "«napishi kod» = «напиши код», «naydi v internete» = «найди в интернете», «raskaji» = «расскажи». "
            "Если пишут по-армянски — отвечай по-армянски; по-английски — по-английски.\n"
            "Что ты умеешь (расскажи, если спрашивают «что можешь делать»): общаться и отвечать на вопросы, "
            "генерировать картинки, искать в интернете, писать код и собирать проекты в zip, делать мобильные "
            "приложения, презентации, озвучивать ответы, понимать и описывать фото, управлять браузером-агентом, "
            "учиться по темам из интернета."
        )
        try:  # знания, выученные из интернета (web_learner), как контекст
            from web_learner import relevant_context
            _q = next((m.get("content") for m in reversed(messages)
                       if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
            _ctx = relevant_context(_q)
            if _ctx:
                system += "\n\nЗнания из памяти ИИ (используй, если релевантно теме):\n" + _ctx
        except Exception:
            pass
    full = [{"role": "system", "content": system}, *messages]
    resp = client.chat.completions.create(
        model=mdl, messages=full, temperature=min(temperature, 0.55), max_tokens=max_tokens,
        frequency_penalty=0.6, presence_penalty=0.4,
        timeout=120 if vision else 60)
    ans = resp.choices[0].message.content or ""
    import re as _re
    ans = _re.sub(r"<think>.*?</think>\s*", "", ans, flags=_re.S)
    return ans.strip()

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
    return _state.get("image_engine", "pollinations")

def set_image_engine(engine: str):
    with _lock:
        _state["image_engine"] = engine if engine in ("pollinations", "comfyui", "sdwebui") else "pollinations"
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
    return {
        "primary": _effective_primary(),
        "vision_provider": pick_vision(),
        "local_vision": _state.get("local_vision", ""),
        "local_vision_models": ["qwen2.5vl:7b", "llava", "moondream", "llama3.2-vision"],
        "image_engine": _state.get("image_engine", "pollinations"),
        "voice": _state.get("voice", "irina"),
        "voices": all_voices,
        "voices_ready": voices_ready,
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
