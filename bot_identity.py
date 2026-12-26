from __future__ import annotations
"""Внешность кастомного бота, self-photo запросы и raw-DSLR промпты."""
import re

from prompt_lang import translate_photo_text

_APPEARANCE_SAVE = re.compile(
    r"("
    r"запомни\s+(свою\s+)?внешность|запомни[,:]?\s+ты\s+|"
    r"zapomni\s+(svoyu\s+|svoju\s+)?vneshnost|zapomni[,:]?\s+ty\s+|"
    r"твоя\s+внешность|tvoya\s+vneshnost|tvoja\s+vneshnost|"
    r"обнови\s+внешность|запиши\s+внешность|"
    r"ты\s+(стройная|стройный|красивая|красивый|блондинка|блондин|брюнетка|брюнет|"
    r"рыжая|рыжий|девушка|женщина|мужчина|парень)|"
    r"ty\s+(stroynaya|stroyniy|stroyny|krasivaya|krasiviy|blondinka|blondin|"
    r"bryunetka|bryunet|ryjaya|ryzhaya|devushka|jenshina|zhenshchina|muzhchina|paren)"
    r")",
    re.I,
)
_APPEARANCE_PREFIX = re.compile(
    r"^(запомни(\s+свою)?\s+внешность|zapomni(\s+svoyu|\s+svoju)?\s+vneshnost|"
    r"твоя\s+внешность|tvoya\s+vneshnost|обнови\s+внешность|запиши\s+внешность)"
    r"\s*[:\-–]?\s*",
    re.I,
)
_SELF_PHOTO = re.compile(
    r"("
    r"себя|сво[еёю]\s+фот|свое\s+фото|свою\s+фотк|svoe\s+foto|svoyo\s+foto|svoye\s+foto|"
    r"svoyu\s+fotk|tvoyo\s+foto|tvoe\s+foto|тво[её]\s+фото|твое\s+фото|"
    r"(tvai|tvoi|твои).{0,48}(fotk|foto|фот|селфи|selfi|selfie)|"
    r"(fotk|foto|фот|селфи|selfi).{0,24}(tvai|tvoi|твои)|"
    r"покажи\s+себя|pokaji\s+sebya|pokazhi\s+sebya|pokaji\s+sebia|"
    r"селфи|selfie|selfi|"
    r"est\s+u\s+teb|есть\s+у\s+теб|"
    r"foto\s+atprav|foto\s+otprav|отправь\s+сво"
    r")",
    re.I,
)
_OBJECT_PHOTO = re.compile(
    r"\b("
    r"машин[аыуе]|mashin[auy]?|car|cars|авто|"
    r"кот[аеуы]?|кошк[ауие]|koshk[auie]?|cat|cats|"
    r"собак[ауие]|sobak[auie]?|dog|dogs|"
    r"пейзаж|landscape|логотип|logo|иконк|"
    r"дом\b|house|город|city|закат|sunset"
    r")\b",
    re.I,
)
_PHOTO_FILLER = re.compile(
    r"\b("
    r"est|u|tebya|tebia|tebja|foto|fota|fotki|fotku|fotka|fotok|photo|photos|picture|pic|"
    r"atpravlya|atprav|otprav|otpravlay|otprvlay|otpravlai|"
    r"otpravlya|prishli|prishl|skini|skin|skidivay|skidyvay|pokaji|pokazhi|pokaz|day|sdelay|sdelai|"
    r"narisuy|selfie|selfi|sebya|sebia|svoe|svoyo|svoye|svoyu|tvoyo|tvoe|tvai|tvoi|"
    r"есть|тебя|фото|фотку|фотки|фотка|отправь|отправьте|пришли|скинь|скидывай|покажи|дай|"
    r"сделай|нарисуй|селфи|себя|своё|свое|свою|твоё|твое|твои|пожалуйста|please"
    r")\b",
    re.I,
)
_FEMALE_HINT = re.compile(
    r"\b(девушка|женщина|брюнетка|блондинка|рыжая|стройная|она|"
    r"devushka|jenshina|zhenshchina|bryunetka|blondinka|stroynaya)\b",
    re.I,
)
_MALE_HINT = re.compile(
    r"\b(мужчина|парень|брюнет|блондин|рыжий|стройный|он|"
    r"muzhchina|paren|bryunet|blondin|stroyniy|stroyny)\b",
    re.I,
)


def normalize_gender(raw: str | None) -> str:
    g = (raw or "").strip().lower()
    if g in ("male", "он", "m", "man", "мужчина", "парень"):
        return "male"
    if g in ("neutral", "они"):
        return "neutral"
    return "female"


def pronouns_for(gender: str) -> str:
    g = normalize_gender(gender)
    if g == "male":
        return "он"
    if g == "neutral":
        return "они"
    return "она"


def subject_en(gender: str) -> str:
    g = normalize_gender(gender)
    if g == "male":
        return "young man"
    if g == "neutral":
        return "young person"
    return "young woman"


def appearance_of(meta: dict | None) -> str:
    meta = meta or {}
    text = str(meta.get("appearance_prompt") or "").strip()
    if text:
        return text
    persona = str(meta.get("system_prompt") or "").strip()
    return persona[:500]


def extract_appearance_update(text: str) -> str | None:
    raw = (text or "").strip()
    if not raw or not _APPEARANCE_SAVE.search(raw):
        return None
    cleaned = _APPEARANCE_PREFIX.sub("", raw).strip(" \t:-–.")
    if cleaned.lower().startswith("ты "):
        cleaned = cleaned[3:].strip()
    elif cleaned.lower().startswith("ty "):
        cleaned = cleaned[3:].strip()
    return cleaned or raw


def gender_hint_from_text(text: str) -> str | None:
    t = text or ""
    female = bool(_FEMALE_HINT.search(t))
    male = bool(_MALE_HINT.search(t))
    if female and not male:
        return "female"
    if male and not female:
        return "male"
    return None


def is_explicit_self_photo(text: str) -> bool:
    return bool(_SELF_PHOTO.search(text or ""))


def is_object_photo_request(text: str) -> bool:
    t = text or ""
    if is_explicit_self_photo(t):
        return False
    return bool(_OBJECT_PHOTO.search(t))


def classify_bot_photo_request(text: str, photo_model_id: str | None = None) -> str:
    """self | named | object — что рисовать в чате кастомного бота."""
    if is_explicit_self_photo(text):
        return "self"
    if (photo_model_id or "").strip():
        return "named"
    if is_object_photo_request(text):
        return "object"
    return "self"


def scene_from_request(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return "natural candid selfie portrait"
    cleaned = _PHOTO_FILLER.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,!?:;")
    translated = translate_photo_text(cleaned) if cleaned else ""
    scene = (translated or cleaned).strip()
    if not scene or scene.lower() in {"photo", "portrait"}:
        return "natural candid selfie portrait"
    return scene


def _dslr_tail() -> str:
    return (
        "raw DSLR photograph, natural skin pores, sharp individual hair strands, "
        "natural soft lighting, looking at the camera"
    )


def build_avatar_prompt(meta: dict | None) -> str:
    meta = meta or {}
    gender = normalize_gender(meta.get("gender"))
    appearance = appearance_of(meta)
    appearance_en = translate_photo_text(appearance) if appearance else ""
    bits = [
        f"raw DSLR portrait photograph of a {subject_en(gender)}",
        appearance,
        appearance_en,
        "head and shoulders portrait, face clearly visible",
        _dslr_tail(),
    ]
    return ". ".join(x for x in bits if x)


def build_self_photo_prompt(meta: dict | None, user_text: str) -> str:
    meta = meta or {}
    name = str(meta.get("name") or meta.get("bot_id") or "bot").strip()
    gender = normalize_gender(meta.get("gender"))
    appearance = appearance_of(meta)
    appearance_en = translate_photo_text(appearance) if appearance else ""
    scene = scene_from_request(user_text)
    bits = [
        (user_text or "").strip(),
        f"photorealistic photo of {name}",
        f"{gender} appearance",
        f"raw DSLR photograph of a {subject_en(gender)}",
        appearance,
        appearance_en,
        scene,
        "same person, consistent face, consistent identity",
        _dslr_tail(),
    ]
    return ". ".join(x for x in bits if x)


def identity_public_fields(meta: dict | None) -> dict:
    meta = meta or {}
    gender = normalize_gender(meta.get("gender"))
    seed = meta.get("photo_seed")
    try:
        seed_i = int(seed) if seed not in (None, "", 0) else None
    except Exception:
        seed_i = None
    return {
        "gender": gender,
        "pronouns_ru": pronouns_for(gender),
        "appearance_prompt": str(meta.get("appearance_prompt") or ""),
        "photo_seed": seed_i,
        "reference_image_url": str(meta.get("reference_image_url") or ""),
        "avatar_url": str(meta.get("avatar_url") or ""),
    }
