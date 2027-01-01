from __future__ import annotations
"""Перевод русских и транслит-запросов на фото в английские SDXL-промпты."""
import re

# Длинные фразы сначала, чтобы «uberite fon» не разбилось раньше времени.
_PHRASES: list[tuple[str, str]] = [
    ("naden ochki", "put eyeglasses on the person, wearing glasses"),
    ("naden achki", "put eyeglasses on the person, wearing glasses"),
    ("nadet ochki", "put eyeglasses on the person, wearing glasses"),
    ("nadet achki", "put eyeglasses on the person, wearing glasses"),
    ("ochki naden", "put eyeglasses on the person, wearing glasses"),
    ("achki naden", "put eyeglasses on the person, wearing glasses"),
    ("одень очки", "put eyeglasses on the person, wearing glasses"),
    ("надень очки", "put eyeglasses on the person, wearing glasses"),
    ("надеть очки", "put eyeglasses on the person, wearing glasses"),
    ("в очках", "wearing glasses"),
    ("v ochkah", "wearing glasses"),
    ("v achkah", "wearing glasses"),
    ("uberite fon", "replace the background with a clean studio backdrop"),
    ("uberi fon", "replace the background with a clean studio backdrop"),
    ("уберите фон", "replace the background with a clean studio backdrop"),
    ("убери фон", "replace the background with a clean studio backdrop"),
    ("sdelay v kostyume", "dress the person in a tailored suit"),
    ("sdelai v kostyume", "dress the person in a tailored suit"),
    ("sdelay v kostume", "dress the person in a tailored suit"),
    ("сделай в костюме", "dress the person in a tailored suit"),
    ("в костюме", "wearing a tailored suit"),
    ("v kostyume", "wearing a tailored suit"),
    ("v kostume", "wearing a tailored suit"),
    ("naden shapku", "put a hat on the person, wearing a hat"),
    ("надень шапку", "put a hat on the person, wearing a hat"),
    ("убери очки", "remove the glasses from the person"),
    ("uberi ochki", "remove the glasses from the person"),
    ("uberi achki", "remove the glasses from the person"),
    ("на пляже", "on the beach"),
    ("na plyaje", "on the beach"),
    ("na plyazhe", "on the beach"),
    ("на кровати", "lying on a bed in a bedroom"),
    ("в кровати", "lying on a bed in a bedroom"),
    ("в спальне", "in a bedroom"),
    ("na krovati", "lying on a bed in a bedroom"),
    ("na kravati", "lying on a bed in a bedroom"),
    ("na krovate", "lying on a bed in a bedroom"),
    ("n akravte", "lying on a bed in a bedroom"),
    ("n krovati", "lying on a bed in a bedroom"),
    ("na kravate", "lying on a bed in a bedroom"),
    ("v spalnye", "in a bedroom"),
    ("v spalne", "in a bedroom"),
    ("в красном платье", "wearing a red dress"),
    ("v krasnom platye", "wearing a red dress"),
    ("v krasnom plate", "wearing a red dress"),
    ("зелёными глазами", "green eyes"),
    ("зелеными глазами", "green eyes"),
    ("zelenymi glazami", "green eyes"),
    ("голубыми глазами", "blue eyes"),
    ("карими глазами", "brown eyes"),
    ("длинные волосы", "long hair"),
    ("короткие волосы", "short hair"),
]

_WORDS: list[tuple[str, str]] = [
    ("девушку", "adult woman"),
    ("девушка", "adult woman"),
    ("девушки", "adult woman"),
    ("devushku", "adult woman"),
    ("devushka", "adult woman"),
    ("devushki", "adult woman"),
    ("мужчину", "man"),
    ("мужчина", "man"),
    ("muzhchina", "man"),
    ("портрет", "portrait"),
    ("portret", "portrait"),
    ("надень", "put on"),
    ("надеть", "put on"),
    ("одень", "put on"),
    ("naden", "put on"),
    ("nadet", "put on"),
    ("очки", "glasses"),
    ("очках", "glasses"),
    ("ochkah", "glasses"),
    ("achkah", "glasses"),
    ("ochki", "glasses"),
    ("achki", "glasses"),
    ("шапку", "hat"),
    ("шапка", "hat"),
    ("shapku", "hat"),
    ("shapka", "hat"),
    ("костюме", "suit"),
    ("костюм", "suit"),
    ("kostyume", "suit"),
    ("kostume", "suit"),
    ("kostyum", "suit"),
    ("платье", "dress"),
    ("платьи", "dress"),
    ("platye", "dress"),
    ("plate", "dress"),
    ("убери", "remove"),
    ("уберите", "remove"),
    ("uberi", "remove"),
    ("uberite", "remove"),
    ("фон", "background"),
    ("fona", "background"),
    ("fon", "background"),
    ("сделай", "make"),
    ("сделайте", "make"),
    ("sdelay", "make"),
    ("sdelai", "make"),
    ("волосы", "hair"),
    ("volosy", "hair"),
    ("улыбку", "smile"),
    ("ulybku", "smile"),
    ("красный", "red"),
    ("красное", "red"),
    ("синий", "blue"),
    ("черный", "black"),
    ("чёрный", "black"),
    ("белый", "white"),
    ("фото", "photo"),
    ("foto", "photo"),
    ("sexy", "glamorous seductive look, attractive"),
    ("сексуальн", "glamorous seductive look, attractive"),
    ("брюнетка", "brunette woman"),
    ("брюнет", "brunette man"),
    ("bryunetka", "brunette woman"),
    ("bryunet", "brunette man"),
    ("блондинка", "blonde woman"),
    ("блондин", "blonde man"),
    ("blondinka", "blonde woman"),
    ("рыжая", "red-haired woman"),
    ("рыжие", "red"),
    ("стройная", "slim figure"),
    ("стройный", "slim athletic figure"),
    ("stroynaya", "slim figure"),
    ("stroyniy", "slim athletic figure"),
    ("фигура", "figure"),
    ("figura", "figure"),
    ("глаза", "eyes"),
    ("глазами", "eyes"),
    ("glaza", "eyes"),
    ("glazami", "eyes"),
    ("зелёные", "green"),
    ("зеленые", "green"),
    ("zelenye", "green"),
    ("zelenymi", "green"),
    ("голубые", "blue"),
    ("карие", "brown"),
    ("пляже", "beach"),
    ("пляж", "beach"),
    ("plyazhe", "beach"),
    ("plyaje", "beach"),
    ("селфи", "selfie"),
    ("красном", "red"),
    ("красная", "red"),
    ("krasnom", "red"),
    ("голые", "nude"),
    ("голая", "nude"),
    ("голый", "nude"),
    ("голую", "nude"),
    ("обнаженная", "nude"),
    ("обнажённая", "nude"),
    ("обнаженный", "nude"),
    ("gole", "nude"),
    ("golie", "nude"),
    ("golye", "nude"),
    ("goliye", "nude"),
    ("golaya", "nude"),
    ("goliy", "nude"),
    ("golyi", "nude"),
    ("goluyu", "nude"),
    ("обнаж", "nude"),
    ("ftoto", "photo"),
    ("fotki", "photo"),
    ("fotku", "photo"),
    ("fotka", "photo"),
    ("кровати", "bed"),
    ("кровать", "bed"),
    ("кровате", "bed"),
    ("krovati", "bed"),
    ("kravati", "bed"),
    ("akravte", "bed"),
    ("kravte", "bed"),
    ("спальне", "bedroom"),
    ("спальня", "bedroom"),
]

_KEEP_HINTS = (
    "glasses", "eyeglasses", "sunglasses", "hat", "suit", "dress", "background",
    "smile", "hair", "red", "blue", "black", "white", "glamorous", "seductive",
    "nude", "bed", "bedroom",
)

_FILLER = re.compile(
    r"\b("
    r"privet|привет|hello|hi|"
    r"moje|mojesh|mozhesh|mozhesh|можешь|можно|"
    r"atprvit|atpravit|atprav|otpravit|otprav|отправь|отправить|"
    r"prishli|пришли|skin|скинь|pokaji|pokazhi|покажи|"
    r"pozhaluysta|пожалуйста|please|"
    r"tvai|tvoi|tvoe|tvoyo|твои|твое|твоё|svoi|svoye|свои|"
    r"foto|fota|ftoto|fotki|fotku|fotka|photo|photos|"
    r"фото|фотки|фотку"
    r")\b",
    re.I,
)


def _norm(text: str) -> str:
    t = (text or "").strip().lower().replace("ё", "е")
    t = t.replace("'", "").replace("`", "")
    t = re.sub(r"[^\w\sа-яa-z0-9+-]+", " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def looks_like_translit_request(text: str) -> bool:
    t = _norm(text)
    if not t:
        return False
    if re.search(r"[а-я]", t):
        return True
    return bool(
        re.search(
            r"\b(privet|foto|ftoto|fotk\w*|atpr\w*|otprav\w*|moje\w*|mozhesh|"
            r"tvai|tvoi|gol(e|ie|ye|aya)|sdelay|sdelai|prishli|pokaji)\b",
            t,
        )
    )


def strip_photo_filler(text: str) -> str:
    cleaned = _FILLER.sub(" ", _norm(text))
    return re.sub(r"\s+", " ", cleaned).strip(" .,!?:;")


def translate_photo_text(text: str) -> str:
    """Вернуть английский смысл запроса. Уже английский текст почти не трогаем."""
    raw = (text or "").strip()
    if not raw:
        return ""
    low = _norm(raw)
    for src, dst in _PHRASES:
        if _norm(src) == low or _norm(src) in low:
            # если фраза покрывает весь запрос — сразу готовый английский
            if _norm(src) == low:
                return dst
    out = low
    for src, dst in _PHRASES:
        ns = _norm(src)
        if ns and ns in out:
            out = out.replace(ns, dst)
    for src, dst in _WORDS:
        ns = _norm(src)
        if not ns:
            continue
        out = re.sub(rf"(?<!\w){re.escape(ns)}(?!\w)", dst, out)
    out = re.sub(r"\s+", " ", out).strip()
    return out or raw


def requested_edit_hints(text: str) -> list[str]:
    en = translate_photo_text(text).lower()
    return [h for h in _KEEP_HINTS if h in en]


def translation_keeps_request(original: str, english: str) -> bool:
    hints = requested_edit_hints(original)
    if not hints:
        return bool((english or "").strip())
    blob = (english or "").lower()
    return all(h in blob for h in hints)


def edit_strength(instruction: str, named: bool = False) -> float:
    en = translate_photo_text(instruction).lower()
    if any(k in en for k in ("background", "backdrop")):
        return 0.68
    if any(k in en for k in ("suit", "dress", "clothes", "costume", "outfit", "shirt")):
        return 0.62
    if any(k in en for k in ("glasses", "eyeglasses", "sunglasses", "hat")):
        return 0.60
    if any(k in en for k in ("glamorous", "seductive", "attractive")):
        return 0.52
    return 0.42 if named else 0.55


def build_edit_prompt(instruction: str) -> str:
    change = translate_photo_text(instruction) or (instruction or "").strip()
    return (
        f"{change}. apply this change clearly and visibly, "
        "same person, same face, same identity, preserve facial features, "
        "preserve body proportions, natural skin, no face morph, no different person, "
        "photorealistic, highly detailed"
    )


def build_generate_prompt(prompt: str) -> str:
    raw = (prompt or "").strip()
    translated = translate_photo_text(raw) or raw
    if looks_like_translit_request(raw):
        cleaned = strip_photo_filler(translated)
        if cleaned:
            translated = cleaned
        translated = re.sub(r"(?:\b[a-z]\.\s*){1,}", " ", translated, flags=re.I)
        translated = re.sub(r"\s+", " ", translated).strip(" .,")
    return translated or raw
