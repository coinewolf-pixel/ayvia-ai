from __future__ import annotations
import chat_persist as cp
import core_store as store


def test_chat_memory_survives_reload(iso_env):
    uid = "user_chat"
    sid = cp.record_turn(uid, None, "меня зовут Мария", "Привет, Мария")
    cp.remember(uid, "city", "Ереван")

    store.close()
    store.configure(iso_env / "ayvia_core.db")

    msgs = cp.load_messages(sid)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "Мария" in str(msgs[0]["content"])
    facts = {f["key"]: f["value"] for f in cp.recall(uid)}
    assert facts.get("user_name") == "Мария"
    assert facts.get("city") == "Ереван"

    packed = cp.packed_for_llm(
        [{"role": "user", "content": "как меня зовут?"}],
        uid,
    )
    blob = " ".join(str(m.get("content")) for m in packed)
    assert "Мария" in blob
    assert "Ереван" in blob


def test_main_chat_memory_not_shared_with_bot(iso_env):
    uid = "user_chat2"
    cp.remember(uid, "note", "main-secret")
    cp.remember(uid, "note", "bot-secret", bot_id="helper")
    main = {f["key"]: f["value"] for f in cp.recall(uid)}
    bot = {f["key"]: f["value"] for f in cp.recall(uid, bot_id="helper")}
    assert main["note"] == "main-secret"
    assert bot["note"] == "bot-secret"
