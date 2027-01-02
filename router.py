"""
Ayvia Router — определяет намерение пользователя:
code, image, search, slides, browse, github, chat.
"""
from __future__ import annotations
import re
import time
from openai import OpenAI
from ai_backend import CONFIG
from intent import wants_photo_request, wants_web_search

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
_RE_CODE = re.compile(
    r"\b(zip|sajt|sayt|site|lending|landing|prilojen\w*|veb|webapp|"
    r"skript\w*|scripts?|programm\w*|igr\w*|bots?)\b",
    re.I,
)
_RE_IMG = re.compile(
    r"\b(narisu|kartink|foto|fota|fotk|izobrajen|izobrazhen|logotip|risunok|sazday|saazday|sdelay|delay|delai|dely|narisuy|нарисуй|создай|картинк|generiuy|generiruy|generir|genereir|sgen|naris|selfi|selfie|portret|portrait|avatar)"
    r"|\bart\b|\bfoto\b|\bфото\b|фотограф|сфотк|фотк|селфи|портрет|аватар|изображен", re.I)
_RE_DRAW_VERB = re.compile(
    r"\b(narisu|narisuy|нарисуй|сгенерир|сгенер|сделай фото|сделать фото|"
    r"draw|generate|render|paint)\b",
    re.I,
)
_RE_QUESTION = re.compile(
    r"^(what|why|how|who|when|where|which|whom|whose|"
    r"is|are|was|were|do|does|did|can|could|should|would|will|"
    r"tell me|explain|please explain|"
    r"что|как|кто|где|зачем|почему|когда|какой|какая|какие|каких|"
    r"расскажи|объясни|подскажи)\b",
    re.I,
)
_RE_NARRATIVE = re.compile(
    r"\b(i met|i saw|yesterday|my friend|we went|вчера я|я видел|я встретил)\b",
    re.I,
)
_RE_PHOTO_TECH = re.compile(
    r"\b(8k|4k|uhd|dslr|bokeh|photorealistic|photo-realistic|photorealism|"
    r"cinematic|film still|raw photo|shot on|35mm|50mm|85mm|studio lighting|"
    r"dramatic lighting|side lighting|natural lighting|indoor lighting|"
    r"soft lighting|rim light|highly detailed|ultra[- ]detailed|"
    r"golden hour|depth of field|looking at the camera|full[- ]body|"
    r"full length|close[- ]up|headshot|soft lighting|"
    r"фотореалист\w*|фотореализм|очень детал\w*|высокая детализац\w*|"
    r"освещен\w*|мягк\w*\s+свет|студийн\w*\s+свет|"
    r"fotorealist\w*|fotorealizm|ochen detal\w*|osveshchen\w*|osveschen\w*)\b",
    re.I,
)
_RE_SUBJECT = re.compile(
    r"\b(woman|women|man|men|girl|boy|person|people|lady|guy|model|"
    r"portrait|face|девушка|девушку|девушки|женщина|женщину|женщины|"
    r"мужчина|мужчину|блондинка|брюнетка|парень|человек|портрет|"
    r"devushk\w*|jenshin\w*|zhenshchin\w*|muzhchin\w*|blondink\w*|"
    r"bryunetk\w*|paren|chelovek)\b",
    re.I,
)
_RE_APPEARANCE = re.compile(
    r"\b(hair|skin|eyes|wearing|dressed|outfit|skirt|dress|shirt|lingerie|"
    r"bodysuit|pale|blonde|brunette|wavy|curly|straight|tall|slim|leather|"
    r"волос\w*|кож\w*|глаз\w*|одет\w*|юбк\w*|плать\w*|бель[её]|"
    r"volos\w*|kozha|kozhe|glaz\w*|odet\w*|yubk\w*|platye)\b",
    re.I,
)
_RE_POSE = re.compile(
    r"\b(pose|poses|pozes|poza|pozy|standing|sitting|leaning|looking|"
    r"pressed|against|raised|wall|armchair|позир|поза|позы|стоит|сидит|"
    r"смотрит|кресл\w*|sidit|stoit|smotrit|kresl\w*)\b",
    re.I,
)
_RE_SEARCH = re.compile(
    r"\b(poisk|poishi|poisch|zagugli|gugli|pogugli|novosti|pogoda)\b"
    r"|погугл|поиск в |новост|погода|в интернете|курс доллара", re.I)
_RE_SLIDES = re.compile(r"\b(prezentac|slayd|slide)", re.I)
_RE_TOOL_HINT = re.compile(
    r"\b(open|browse|visit|goto|download|search|google|youtube|github|commit|"
    r"draw|paint|render|generate|code|script|slide|slides|"
    r"открой|зайди|скачай|нарисуй|поиск|гитхаб|презентац)\b",
    re.I,
)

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


def looks_like_image_prompt(text: str) -> bool:
    """English/Russian visual prompts without an explicit 'draw/photo' verb."""
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(("?", "？")):
        return False
    low = t.lower()
    if _RE_QUESTION.search(low) or _RE_NARRATIVE.search(low):
        return False
    if _RE_IMG.search(low):
        return True
    if re.search(r"\b(photo|photos|picture|pictures|portrait|portraits|image of|photo of|pic of|selfie|selfi|avatar)\b", low):
        return True
    if re.search(r"(портрет|селфи|аватар|фотк|изображен|картинк)", low):
        return True
    words = t.split()
    if (
        re.search(r"\b(pose|poses|pozes|poza|pozy|позир|поза|позы)\b", low)
        and len(words) <= 6
        and not _RE_CODE.search(low)
    ):
        return True
    commas = t.count(",")
    subject = bool(_RE_SUBJECT.search(low))
    appearance = bool(_RE_APPEARANCE.search(low))
    pose = bool(_RE_POSE.search(low))
    tech = bool(_RE_PHOTO_TECH.search(low))
    if commas >= 3 and subject and (appearance or pose or tech):
        return True
    if tech and (subject or appearance or pose):
        return True
    if subject and appearance and (pose or commas >= 2):
        return True
    if subject and pose and (appearance or tech or commas >= 1):
        return True
    return False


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
    if wants_photo_request(t):
        return "image"
    if _RE_IMG.search(low):
        question = t.endswith(("?", "？")) or bool(_RE_QUESTION.search(low))
        if not question or _RE_DRAW_VERB.search(low):
            return "image"
    # Descriptive prompts can contain words like "bottom"; check them before code.
    if looks_like_image_prompt(t):
        return "image"
    if _RE_SLIDES.search(low):
        return "slides"
    if wants_web_search(t) or _RE_SEARCH.search(low):
        return "search"
    if _RE_CODE.search(low) or is_build_cmd(low) or is_big_project(low):
        return "code"
    # Plain chat must not wait on a second Ollama classify call.
    if t.endswith(("?", "？")) or _RE_QUESTION.search(low) or not _RE_TOOL_HINT.search(low):
        _classify_cache[low] = (time.time(), "chat")
        return "chat"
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
            timeout=8,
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
