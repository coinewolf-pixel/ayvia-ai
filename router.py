"""
Ayvia Router — определяет намерение пользователя:
code, image, search, slides, browse, github, chat.
"""
from __future__ import annotations
import re
import time
from openai import OpenAI
from ai_backend import CONFIG

_classify_cache: dict[str, tuple[float, str]] = {}
_CLASSIFY_TTL = 45.0
_client: OpenAI | None = None


def _oa() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    return _client

INSTR = (
    "Ты классификатор запросов к ИИ-ассистенту. Верни РОВНО ОДНО слово из списка: "
    "code, image, search, slides, browse, github, chat. Без пояснений.\n"
    "browse — просьба открыть конкретный сайт/ссылку (http/https/домен) и проанализировать его.\n"
    "github — просьба опубликовать, закоммитить, обновить код в репозитории GitHub.\n"
    "code — просьба создать/написать программу, сайт, скрипт, бота или отдать zip.\n"
    "image — просьба нарисовать картинку, логотип, арт или сгенерировать фото.\n"
    "search — просьба найти информацию или новости в интернете.\n"
    "slides — просьба сделать презентацию.\n"
    "chat — обычный разговор, вопрос или объяснение."
)

_RE_URL = re.compile(r"(?:https?://)?(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?:/[^\s]*)?", re.I)
_RE_GITHUB = re.compile(r"\b(github|гитхаб|коммит|commit|пуш|push|репозитор|опубликуй в гит|publikuy)\b", re.I)
_RE_CODE = re.compile(r"\b(zip|sajt|sayt|site|lending|landing|prilojen|veb|webapp|skript|script|programm|igr|bot)", re.I)
_RE_IMG = re.compile(
    r"\b(narisu|kartink|foto|izobrajen|logotip|risunok|sazday|saazday|sdelay|delay|delai|dely|narisuy|нарисуй|создай|картинк|generiuy|generiruy|generir|genereir|sgen|naris)"
    r"|\bart\b|\bfoto\b", re.I)
_RE_SEARCH = re.compile(
    r"\b(naydi|naidi|najdi|poisk|poishi|poisch|zagugli|gugli|pogugli|novosti|pogoda)\b"
    r"|\bkurs\b|найди|найти|поищ|погугл|поиск|новост|погода|в интернете|курс доллара", re.I)
_RE_SLIDES = re.compile(r"\b(prezentac|slayd|slide)", re.I)

_RE_BIG = re.compile(
    r"\b(crm|erp|saas|bot|бот|sistem|систем|platform|платформ|marketplace|"
    r"magazin|магазин|soc|соцсет|dashboard|panel|панел|prilojen|приложен|servis|сервис)", re.I
)
_RE_BUILD = re.compile(
    r"\b(sobery|собери|soberi|sdelay variant|делай|build|generiruy|генери|variant|вариант|go)\b", re.I
)


def is_big_project(text: str) -> bool:
    return bool(_RE_BIG.search(text or ""))


def is_build_cmd(text: str) -> bool:
    return bool(_RE_BUILD.search(text or ""))


def extract_url(text: str) -> str | None:
    m = _RE_URL.search(text or "")
    if not m: return None
    u = m.group(0).rstrip(".,;)")
    return u if u.startswith(("http://", "https://")) else "https://" + u


def classify(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "chat"
    low = t.lower()
    if extract_url(t):
        return "browse"
    if _RE_GITHUB.search(low):
        return "github"
    if "zip" in low:
        return "code"
    if _RE_IMG.search(low):
        return "image"
    if _RE_SLIDES.search(low):
        return "slides"
    if _RE_SEARCH.search(low):
        return "search"
    if _RE_CODE.search(low) or is_build_cmd(low) or is_big_project(low):
        return "code"
    now = time.time()
    hit = _classify_cache.get(low)
    if hit and now - hit[0] < _CLASSIFY_TTL:
        return hit[1]
    try:
        client = _oa()
        r = client.chat.completions.create(
            model=CONFIG["model"],
            messages=[{"role": "system", "content": INSTR}, {"role": "user", "content": t}],
            temperature=0,
            max_tokens=6,
            timeout=20,
        )
        out = (r.choices[0].message.content or "").strip().lower()
        for k in ("browse", "github", "slides", "image", "search", "code", "chat"):
            if k in out:
                _classify_cache[low] = (now, k)
                if len(_classify_cache) > 256:
                    _classify_cache.clear()
                return k
    except Exception:
        pass
    return "chat"


def is_mobile(text: str) -> bool:
    """Триггер: запрос на мобильное приложение (android/ios/apk/flutter/react native/pwa)."""
    from mobile_builder import is_mobile_request
    return is_mobile_request(text)


def is_learn(text: str) -> bool:
    """Триггер: самообучение из интернета («изучи в интернете…», «learn topic…»)."""
    from web_learner import is_learn_request
    return is_learn_request(text)
