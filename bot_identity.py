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
    r"(tvai|tvoi|tvo[ie]|твои).{0,48}(fotk|foto|ftoto|фот|селфи|selfi|selfie)|"
    r"(fotk|foto|ftoto|фот|селфи|selfi).{0,24}(tvai|tvoi|твои)|"
    r"покажи\s+себя|pokaji\s+sebya|pokazhi\s+sebya|pokaji\s+sebia|"
    r"селфи|selfie|selfi|"
    r"est\s+u\s+teb|есть\s+у\s+теб|"
    r"foto\s+atprav|foto\s+otprav|ftoto|отправь\s+сво|"
    r"(gol(e|ie|ye|aya|iy)|гол(ые|ая|ый|ую)).{0,32}(fotk|foto|ftoto|фот)|"
    r"(fotk|foto|ftoto|фот).{0,32}(gol(e|ie|ye|aya|iy)|гол(ые|ая|ый|ую))"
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
    r"est|u|tebya|tebia|tebja|foto|fota|ftoto|fotki|fotku|fotka|fotok|photo|photos|picture|pic|"
    r"atpravlya|atprav|atpravit|atprvit|otprav|otpravit|otpravlay|otprvlay|otpravlai|"
    r"otpravlya|prishli|prishl|skini|skin|skidivay|skidyvay|pokaji|pokazhi|pokaz|day|sdelay|sdelai|"
    r"narisuy|selfie|selfi|sebya|sebia|svoe|svoyo|svoye|svoyu|tvoyo|tvoe|tvai|tvoi|"
    r"privet|hello|hi|moje|mojesh|mozhesh|pozhaluysta|"
    r"есть|тебя|фото|фотку|фотки|фотка|отправь|отправьте|пришли|скинь|скидывай|покажи|дай|"
    r"сделай|нарисуй|селфи|себя|своё|свое|свою|твоё|твое|твои|пожалуйста|please|привет|можешь"
    r")\b",
    re.I,
)
_NUDE = re.compile(
    r"\b(gol(e|ie|ye|iye|aya|iy|yi|uyu)|nude|naked|nsfw|"
    r"гол(ые|ая|ый|ую|ым)|обнаж\w*|раздет\w*|без\s+одежды)\b",
    re.I,
)
_BED = re.compile(
    r"("
    r"на\s+кроват|в\s+кроват|в\s+спальн|"
    r"\b(na|n)\s*(krovat|kravat|akravt)\w*|"
    r"\bakravte\b|\bkrovati\b|\bkravati\b|\bbedroom\b|\bon\s+a\s+bed\b"
    r")",
    re.I,
)
_SCENE_CHANGE = re.compile(
    r"("
    r"nude|naked|bed|bedroom|beach|пляж|dress|плать|suit|костюм|"
    r"full[- ]body|в полный рост|pose|поз|"
    r"shower|душ|ванн|bath|bathroom|кухн|kitchen"
    r")",
    re.I,
)
_PHOTO_FOLLOWUP = re.compile(
    r"("
    r"^\s*(a|á|а)\s+|"
    r"\b(eshche|eshe|eshyo|ischyo)\b|"
    r"\b(ещё|еще)\b|"
    r"\b(vdushe|v\s*dushe|в\s*душе|v\s*dush)\b|"
    r"\b(v\s*vann\w*|vvannoy|в\s*ванн\w*)\b|"
    r"\b(na\s*plyazh\w*|na\s*plyaj\w*|на\s*пляж\w*)\b|"
    r"\b(v\s*kuhne|на\s*кухн|na\s*kuhne)\b|"
    r"\b(v\s*postel\w*|в\s*постел\w*)\b"
    r")",
    re.I,
)
_FOLLOWUP_PLACE = re.compile(
    r"("
    r"душ|ванн|пляж|кухн|постел|кроват|улиц|машин|"
    r"dush|vann|plyazh|plyaj|kuhn|postel|krovat|"
    r"shower|bath|beach|kitchen|bed"
    r")",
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
        return "adult man"
    if g == "neutral":
        return "adult person"
    return "adult woman"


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


def is_photo_followup(text: str) -> bool:
    """Short continuation after a self-photo: «a vdushe est», «ещё», «а на пляже»."""
    t = (text or "").strip()
    if not t or len(t) > 80:
        return False
    if is_explicit_self_photo(t):
        return False
    if _PHOTO_FOLLOWUP.search(t) and (_FOLLOWUP_PLACE.search(t) or re.search(r"\b(eshche|eshe|ещё|еще)\b", t, re.I)):
        return True
    # Bare «a vdushe est» / «а в душе есть?» without the word photo.
    if re.match(r"^\s*(a|а)\s+", t, re.I) and _FOLLOWUP_PLACE.search(t):
        return True
    if re.fullmatch(r"\s*(eshche|eshe|ещё|еще)(\s+(odno|odnu|foto|фото|raz|раз))?\s*[?？!]?\s*", t, re.I):
        return True
    return False


def previous_was_self_photo(
    messages: list | None,
    extra_user_texts: list[str] | None = None,
    current_text: str | None = None,
) -> bool:
    texts: list[str] = []
    for item in extra_user_texts or []:
        if item:
            texts.append(str(item))
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            bits = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    bits.append(str(part.get("text") or ""))
            if bits:
                texts.append(" ".join(bits))
    current = (current_text or "").strip()
    if current and texts and texts[-1].strip() == current:
        texts = texts[:-1]
    elif current_text is None and texts:
        texts = texts[:-1]
    for text in reversed(texts[-8:]):
        raw = (text or "").strip()
        if not raw:
            continue
        if is_photo_followup(raw):
            continue
        if is_explicit_self_photo(raw):
            return True
        try:
            from intent import wants_photo_request
            if wants_photo_request(raw) and classify_bot_photo_request(raw) == "self":
                return True
        except Exception:
            pass
        return False
    return False


def classify_bot_photo_request(text: str, photo_model_id: str | None = None) -> str:
    """self | named | object — что рисовать в чате кастомного бота."""
    if is_explicit_self_photo(text):
        return "self"
    if (photo_model_id or "").strip():
        return "named"
    if is_object_photo_request(text):
        return "object"
    try:
        from intent import wants_photo_request
        from router import looks_like_image_prompt
        # A pasted visual prompt is a scene request, not the bot's own selfie.
        if looks_like_image_prompt(text) and not wants_photo_request(text):
            return "object"
    except Exception:
        pass
    return "self"


def requested_nude(text: str) -> bool:
    return bool(_NUDE.search(text or ""))


def requested_bed(text: str) -> bool:
    raw = text or ""
    if _BED.search(raw):
        return True
    return "bed" in translate_photo_text(raw).lower()


def wants_scene_change(text: str) -> bool:
    raw = text or ""
    if requested_nude(raw) or requested_bed(raw):
        return True
    blob = (raw + " " + translate_photo_text(raw)).lower()
    if _SCENE_CHANGE.search(blob):
        return True
    return bool(re.search(r"(душ|dush|shower|ванн|vann|bath|пляж|plyazh|plyaj|beach)", blob))


def scene_from_request(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return "natural candid selfie portrait"
    cleaned = _PHOTO_FILLER.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,!?:;")
    translated = translate_photo_text(cleaned) if cleaned else ""
    scene = (translated or cleaned).strip()
    scene = _PHOTO_FILLER.sub(" ", scene)
    scene = re.sub(r"\b(privet|hello|photo|portrait)\b", " ", scene, flags=re.I)
    scene = re.sub(r"\s+", " ", scene).strip(" .,!?:;")
    bits = []
    if requested_nude(raw) or "nude" in scene.lower():
        bits.append("nude, unclothed, natural body")
        scene = re.sub(r"\b(nude|naked|gole|golie|golye|golaya)\b", " ", scene, flags=re.I)
        scene = re.sub(r"\s+", " ", scene).strip(" .,!?:;")
    if requested_bed(raw) or "bed" in scene.lower() or "bedroom" in scene.lower():
        bits.append("lying on a bed in a bedroom, rumpled sheets, bedroom interior")
        scene = re.sub(
            r"\b(lying on a bed in a bedroom|on a bed|bed|bedroom|krovati|akravte|n akravte)\b",
            " ",
            scene,
            flags=re.I,
        )
        scene = re.sub(r"\s+", " ", scene).strip(" .,!?:;")
    if scene and scene.lower() not in {"photo", "portrait", "nude", "n", "a"}:
        bits.append(scene)
    blob = (raw + " " + translated).lower()
    if re.search(r"(душ|dush|shower)", blob):
        bits.append("in the shower, wet hair, bathroom tiles, water droplets")
        scene = re.sub(r"\b(vdushe|v dushe|dushe|shower|в душе)\b", " ", scene, flags=re.I)
        scene = re.sub(r"\s+", " ", scene).strip(" .,!?:;")
    if re.search(r"(ванн|vann|bath)", blob):
        bits.append("in the bathroom, bathtub, bathroom interior")
        scene = re.sub(r"\b(vannoy|v vannoy|bathroom|bath|в ванной)\b", " ", scene, flags=re.I)
        scene = re.sub(r"\s+", " ", scene).strip(" .,!?:;")
    if requested_nude(raw) or requested_bed(raw):
        bits.append("medium full body shot, body visible, not a face-only crop")
    if scene and scene.lower() not in {"photo", "portrait", "nude", "n", "a", "est", "a est"}:
        if scene not in bits:
            bits.append(scene)
    if not bits:
        return "natural candid selfie portrait"
    return ", ".join(bits)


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
    appearance_bits = []
    for item in (appearance_en, appearance):
        text = (item or "").strip()
        if text and text.lower() not in {name.lower(), "s", "bot"} and text not in appearance_bits:
            appearance_bits.append(text)
    bits = [
        f"photorealistic photo of the same {subject_en(gender)}",
        name if len(name) > 1 else "",
        *appearance_bits,
        scene,
        "same person, consistent face, consistent identity",
        "medium full body shot, body visible, not a face-only crop" if (requested_nude(user_text) or requested_bed(user_text)) else "looking at the camera",
        _dslr_tail(),
    ]
    prompt = ". ".join(x for x in bits if x)
    prompt = re.sub(r"\b(privet|atprav\w*|otprav\w*|tvai|tvoi|fotk\w*|ftoto|moje\w*)\b", " ", prompt, flags=re.I)
    prompt = re.sub(r"(?:\b[a-z]\.\s*)+", " ", prompt, flags=re.I)
    return re.sub(r"\s+", " ", prompt).strip(" .,")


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
