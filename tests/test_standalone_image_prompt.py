from __future__ import annotations

import json
import subprocess
from pathlib import Path

import bot_identity
import router
from reply_guard import looks_like_fake_media_plan
from tests.conftest import register
from tests.test_image_intent_routing import _fake_generate

ROOT = Path(__file__).resolve().parent.parent

LIVE_IMAGE_PROMPT = (
    "Tall elegant blonde woman with long straight blonde hair, fair skin, beautiful face, "
    "wearing sheer black lace bodysuit lingerie with deep cleavage and high-cut bottom, "
    "sitting on a dark leather armchair, legs slightly apart, one hand resting on the armrest, "
    "soft warm indoor lighting, photorealistic, highly detailed skin and lace, sensual elegant mood, 8k"
)
LIVE_FAKE_REPLY = (
    "Новый план задачи\n"
    "Сценарий видеоролика\n"
    "python generate_photo.py --prompt portrait\n"
    "ffmpeg -i frames.mp4 out.mp4"
)
RU_PROMPT = (
    "Высокая стройная блондинка с длинными прямыми волосами, светлая кожа, "
    "красивое лицо, сидит в тёмном кожаном кресле, мягкий тёплый свет, "
    "фотореалистично, очень детально, 8k"
)
TRANSLIT_PROMPT = (
    "vysokaya stroynaya blondinka s dlinnymi volosami, svetlaya kozha, "
    "sidit v kozhanom kresle, myagkiy svet, fotorealisticheski, 8k"
)


def test_live_english_prompt_is_image_not_code():
    assert router.looks_like_image_prompt(LIVE_IMAGE_PROMPT) is True
    assert router.classify(LIVE_IMAGE_PROMPT) == "image"
    assert router.looks_like_image_prompt(RU_PROMPT) is True
    assert router.classify(RU_PROMPT) == "image"
    assert router.looks_like_image_prompt(TRANSLIT_PROMPT) is True
    assert router.classify(TRANSLIT_PROMPT) == "image"
    assert router.classify("напиши скрипт для бота") == "code"
    assert bot_identity.classify_bot_photo_request(LIVE_IMAGE_PROMPT) == "object"


def test_live_fake_plan_reply_is_detected():
    assert looks_like_fake_media_plan(LIVE_FAKE_REPLY) is True
    assert looks_like_fake_media_plan("Новый план задачи") is True
    assert looks_like_fake_media_plan("Сценарий видеоролика") is True
    assert looks_like_fake_media_plan("Привет, как дела?") is False


def test_bot_standalone_prompt_queues_sd_with_user_text(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))
    monkeypatch.setattr(
        "bots_manager.chat_as_bot",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("bot chat must not run")),
    )
    monkeypatch.setattr(router, "_oa", lambda: (_ for _ in ()).throw(AssertionError("classify LLM must not run")))

    with TestClient(server.app) as client:
        user = register(client, "prompt-bot@example.com", name="Prompt")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Liit", "appearance_prompt": "short hair", "photo_seed": 77},
        ).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": LIVE_IMAGE_PROMPT}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        payload = body["task"]["payload"]
        assert payload.get("self_photo") is False
        prompt = payload.get("prompt") or ""
        assert "blonde woman" in prompt
        assert "high-cut bottom" in prompt
        assert "Liit" not in prompt

        api = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": LIVE_IMAGE_PROMPT}]},
        )
        assert api.status_code == 200, api.text
        api_body = api.json()
        assert api_body["type"] == "task", api_body
        assert api_body["task"]["payload"].get("self_photo") is False
        assert "photorealistic" in (api_body["task"]["payload"].get("prompt") or "")


def test_fake_plan_without_prior_self_photo_queues_generation(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr("bots_manager.chat_as_bot", lambda *_a, **_k: LIVE_FAKE_REPLY)
    # Force the request through bot chat so the interceptor, not the intent gate, handles it.
    monkeypatch.setattr(server, "_bot_wants_photo", lambda *_a, **_k: False)

    with TestClient(server.app) as client:
        user = register(client, "fake-live@example.com", name="Guard")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Liit", "appearance_prompt": "short hair", "photo_seed": 77},
        ).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": LIVE_IMAGE_PROMPT}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        assert body["task"]["payload"].get("self_photo") is False
        assert "generate_photo.py" not in str(body)
        assert "blonde woman" in (body["task"]["payload"].get("prompt") or "")


def test_code_block_highlighter_does_not_leak_span_markup():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "app.css").read_text(encoding="utf-8")
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "code-acts" in js
    assert ".code-block .code-acts" in css
    assert "gap:12px" in css
    assert "app.js?v=20270102-1" in html

    script = f"""
const src = {json.dumps(js)};
function extract(name) {{
  const needle = "function " + name;
  const start = src.indexOf(needle);
  if (start < 0) throw new Error("missing " + name);
  const brace = src.indexOf("{{", start);
  let depth = 0;
  for (let i = brace; i < src.length; i++) {{
    if (src[i] === "{{") depth++;
    else if (src[i] === "}}") {{
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }}
  }}
  throw new Error("unclosed " + name);
}}
eval(extract("esc"));
eval(extract("highlightCode"));
const html = highlightCode("# Команда для объединения кадров в видеофайл\\nffmpeg -i in.mp4 out.mp4");
if (html.includes('<span <span')) throw new Error(html);
if (!html.includes('<span class="cm"># Команда для объединения кадров в видеофайл</span>')) throw new Error(html);
if (html.replace(/<[^>]+>/g, "").includes('class="cm"')) throw new Error(html);
console.log("ok");
"""
    out = subprocess.check_output(["node", "-e", script], text=True)
    assert out.strip() == "ok"
