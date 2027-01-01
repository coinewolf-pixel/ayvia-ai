from __future__ import annotations
"""Детекторы намерений: фото (кириллица + транслит) и явный поиск."""
import re

_PHOTO_WORD = re.compile(
    r"("
    r"\b(foto|fota|ftoto|ftotk\w*|fotk\w*|photo|photos|picture|pictures|pic|pics|"
    r"selfie|selfies|selfi|portret\w*|portrait|portraits|avatar|avatars|"
    r"kartink\w*|izobrajen\w*|izobrazhen\w*)\b|"
    r"фото|фотк|снимок|снимк|селфи|картинк|портрет|аватар|изображен"
    r")",
    re.I,
)
_SEND_OR_MAKE = re.compile(
    r"(atpr?v\w*|atprav|otprav|otprvl|отправ|prishl|пришл|skin(i|ь)?|скинь|скин|"
    r"skidivay|skidyvay|skidyvai|скидывай|"
    r"pokaji|pokazhi|pokaz|покаж|дай\b|\bday\b|"
    r"sdelay|sdelai|сделай|сделать|narisuy|нарисуй|generi|сгенер|"
    r"sbros|кинь|kinь|\bkin\b|"
    r"moje[sh]*|mozhesh|можешь|"
    r"\b(send|show|generate|draw|paint|render)\b)",
    re.I,
)
_ASK_PHOTO = re.compile(
    r"(est\s+u\s+teb[ya]|есть\s+у\s+теб|"
    r"tvoyo\s+foto|tvoe\s+foto|тво[её]\s+фото|сво[её]\s+фото|svoe\s+foto|svoyo\s+foto|"
    r"(tvai|tvoi|tvo[ie]|твои).{0,48}(fotk|foto|ftoto|фот)|svoyu\s+fotk|свою\s+фотк|"
    r"moe\s+foto|мо[её]\s+фото|foto\s+atprav|foto\s+otprav|"
    r"(gol(e|ie|ye|aya|iy|ye|ые|ая|ый)).{0,24}(fotk|foto|ftoto|фот)|"
    r"(fotk|foto|ftoto|фот).{0,24}(gol(e|ie|ye|aya|iy|ые|ая|ый))|"
    r"your\s+photos?)",
    re.I,
)
_PHOTO_QUESTION_ABOUT = re.compile(
    r"^(что\s+такое|what\s+is|how\s+does|как\s+работает)\b",
    re.I,
)
_SEARCH_EXPLICIT = re.compile(
    r"("
    r"погугл|загугл|в интернете|в сети|новост|погод|курс доллара|"
    r"найди\s+в\s+(интернет|сети|гугл)|найти\s+в\s+(интернет|сети)|"
    r"поищи\s+в\s+(интернет|сети)|поиск\s+в\s+(интернет|сети)|"
    r"\b(gugli|pogugli|zagugli|novosti|pogoda)\b|"
    r"\b(naydi|naidi|najdi)\b.+\b(internet|seti|google|gugl)\b|"
    r"\bpoisk\b"
    r")",
    re.I,
)


def wants_photo_request(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _PHOTO_QUESTION_ABOUT.search(t):
        return False
    if t.endswith(("?", "？")) and not _SEND_OR_MAKE.search(t) and not _ASK_PHOTO.search(t):
        # «что такое фото?» остаётся чатом; «есть фото?» / «foto?» с просьбой — нет
        if not _PHOTO_WORD.search(t):
            return False
        if re.match(r"^(что|как|why|what|how)\b", t, re.I):
            return False
    has_photo = bool(_PHOTO_WORD.search(t))
    if not has_photo:
        return False
    if _ASK_PHOTO.search(t) or _SEND_OR_MAKE.search(t):
        return True
    # голое «фото девушки» / «fotki» / «портрет» / «селфи» в короткой просьбе
    if has_photo:
        if re.match(r"^(что|как|why|what|how)\b", t, re.I):
            return False
        return True
    return False


def wants_web_search(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(_SEARCH_EXPLICIT.search(t))


_SCREEN_AGENT = re.compile(
    r"("
    r"экран\s*ии|экране\s*ии|screen\s*agent|browser\s*agent|браузер[- ]?агент|"
    r"\b(открой|otkroy|зайди|zaydi|зайти)\b|"
    r"\b(open|visit|browse|goto)\b|"
    r"посмотри сайт|изучи сайт|"
    r"\b(скачай|скачать|download)\b|"
    r"(найди|поищи|search).{0,48}(на сайте|on (the )?site|в браузере|in (the )?browser)"
    r")",
    re.I,
)
_SCREEN_QUESTION = re.compile(
    r"^(что|как|why|what|how|зачем|почему)\b",
    re.I,
)


def wants_screen_agent(text: str) -> bool:
    """User command to open/browse/download through the live AI screen agent."""
    t = (text or "").strip()
    if not t:
        return False
    if (t.endswith(("?", "？")) or _SCREEN_QUESTION.search(t)) and not re.search(
        r"https?://|(?:[a-z0-9-]+\.)+[a-z]{2,}", t, re.I
    ):
        return False
    return bool(_SCREEN_AGENT.search(t))
