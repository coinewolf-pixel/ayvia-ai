"""
Ayvia Router — определяет, что хочет пользователь, на любом языке и транслите,
и возвращает одно из: code, image, search, slides, chat.

Так ассистенту не нужны точные кнопки/слова: пишешь «sdelay lending i day zip»
или «нарисуй кота» — он сам понимает и делает нужное.
"""
from __future__ import annotations
import re

from openai import OpenAI

from ai_backend import CONFIG

INSTR = (
    "Ты классификатор запросов к ИИ-ассистенту. Верни РОВНО ОДНО слово из списка: "
    "code, image, search, slides, chat. Без пояснений.\n"
    "code — просьба создать/сделать/написать программу, сайт, лендинг, веб-приложение, "
    "скрипт, игру, бота, или отдать код/zip.\n"
    "image — просьба нарисовать или сгенерировать картинку, фото, изображение, логотип, арт.\n"
    "search — просьба найти в интернете, узнать свежие новости или актуальные факты.\n"
    "slides — просьба сделать презентацию или слайды.\n"
    "chat — обычный вопрос, разговор, объяснение, совет, перевод.\n"
    "Пользователь часто пишет транслитом (русский латиницей). Примеры:\n"
    "'sdelay lending i day zip' => code\n"
    "'mojes sazda web prilojenie' => code\n"
    "'napishi telegram bota na python' => code\n"
    "'narisuy kota v shlyape' => image\n"
    "'sdelay kartinku logotip' => image\n"
    "'naydi novosti pro armeniyu' => search\n"
    "'chto segodnya s kursom dollara' => search\n"
    "'sdelay prezentaciyu pro kosmos' => slides\n"
    "'privet kak dela' => chat\n"
    "'chto takoe api' => chat\n"
)

# Явные подсказки — срабатывают мгновенно, без обращения к модели.
# Основы слов (без хвостового \b), т.к. транслит склоняется: prilojenie, prezentaciyu…
_RE_CODE = re.compile(r"\b(zip|sajt|sayt|site|lending|lendig|landing|prilojen|prilaj|"
                      r"veb|webapp|skript|script|programm|prilozhen|igr|bot)", re.I)
_RE_IMG = re.compile(r"\b(narisu|kartink|foto|izobrajen|izobrazhen|logotip|risunok)|\bart\b", re.I)
_RE_SEARCH = re.compile(r"\b(naydi|naidi|poisk|poishi|poisch|zagugli|gugli|novosti)\b|\bkurs\b", re.I)
_RE_SLIDES = re.compile(r"\b(prezentac|prezintac|slayd|slide)", re.I)


_RE_BIG = re.compile(
    r"\b(crm|erp|saas|bot|бот|sistem|систем|platform|платформ|marketplace|marketplejs|"
    r"magazin|магазин|soc|соцсет|dashboard|panel|панел|prilojen|приложен|servis|сервис|"
    r"birj|бирж|igr|игр)", re.I)
_RE_BUILD = re.compile(
    r"\b(sobery|собери|soberi|sdelay variant|делай|build|generiruy|генери|variant|вариант|go)\b", re.I)


def is_big_project(text: str) -> bool:
    return bool(_RE_BIG.search(text or ""))


def is_build_cmd(text: str) -> bool:
    return bool(_RE_BUILD.search(text or ""))


def classify(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "chat"
    low = t.lower()
    # мгновенные подсказки (кириллица уже ловится моделью, тут — транслит/англ.)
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
    # иначе — спрашиваем модель
    try:
        client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
        r = client.chat.completions.create(
            model=CONFIG["model"],
            messages=[{"role": "system", "content": INSTR},
                      {"role": "user", "content": t}],
            temperature=0, max_tokens=4)
        out = (r.choices[0].message.content or "").strip().lower()
        for k in ("slides", "image", "search", "code", "chat"):
            if k in out:
                return k
    except Exception:
        pass
    return "chat"
