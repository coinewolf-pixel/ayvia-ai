from __future__ import annotations
import bots_manager as bm
import chat_persist as cp


def test_per_bot_memory_and_chat_are_isolated(iso_env):
    uid = "user_a"
    a = bm.create_bot(uid, "Alpha", system_prompt="ты альфа")
    b = bm.create_bot(uid, "Beta", system_prompt="ты бета")
    bm.remember(uid, a["bot_id"], "secret", "alpha-only")
    bm.remember(uid, b["bot_id"], "secret", "beta-only")
    bm.append_history(uid, a["bot_id"], "user", "привет альфа")
    bm.append_history(uid, a["bot_id"], "assistant", "я альфа")
    bm.append_history(uid, b["bot_id"], "user", "привет бета")

    mem_a = {x["key"]: x["value"] for x in bm.recall(uid, a["bot_id"])}
    mem_b = {x["key"]: x["value"] for x in bm.recall(uid, b["bot_id"])}
    assert mem_a["secret"] == "alpha-only"
    assert mem_b["secret"] == "beta-only"

    hist_a = bm.recent_history(uid, a["bot_id"], limit=10)
    hist_b = bm.recent_history(uid, b["bot_id"], limit=10)
    assert any("альфа" in str(x.get("content")) for x in hist_a)
    assert all("альфа" not in str(x.get("content")) for x in hist_b)
    assert any("бета" in str(x.get("content")) for x in hist_b)

    # persist across "reload"
    bm._migrated = True
    again = {x["key"]: x["value"] for x in bm.recall(uid, a["bot_id"])}
    assert again["secret"] == "alpha-only"
    sys_a = bm.system_for_bot(uid, a["bot_id"])
    sys_b = bm.system_for_bot(uid, b["bot_id"])
    assert "alpha-only" in sys_a and "beta-only" not in sys_a
    assert "beta-only" in sys_b and "alpha-only" not in sys_b
    assert "ты альфа" in sys_a
