from __future__ import annotations
import base64

from tests.conftest import register

_PNG_B64 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
).decode()


def test_two_users_are_fully_isolated(api_client):
    a = register(api_client, "alice@example.com", name="Alice")
    b = register(api_client, "bob@example.com", name="Bob")
    ha, hb = a["headers"], b["headers"]
    uid_a, uid_b = a["user_id"], b["user_id"]

    # bots
    ra = api_client.post("/bots", headers=ha, json={"name": "AliceBot", "system_prompt": "alice persona"})
    rb = api_client.post("/bots", headers=hb, json={"name": "BobBot", "system_prompt": "bob persona"})
    assert ra.status_code == 200 and rb.status_code == 200
    bot_a = ra.json()["bot"]["bot_id"]
    bot_b = rb.json()["bot"]["bot_id"]

    listed_a = api_client.get("/bots", headers=ha).json()["bots"]
    listed_b = api_client.get("/bots", headers=hb).json()["bots"]
    assert [x["bot_id"] for x in listed_a] == [bot_a]
    assert [x["bot_id"] for x in listed_b] == [bot_b]

    # A cannot read/edit/delete B's bot even if guessing ids
    assert api_client.get(f"/bots/{uid_b}", headers=ha).status_code == 403
    assert api_client.get(f"/bots/{uid_a}/{bot_b}", headers=ha).status_code == 404
    assert api_client.get(f"/bots/{uid_b}/{bot_b}", headers=ha).status_code == 403
    assert api_client.patch(f"/bots/{uid_a}/{bot_b}", headers=ha, json={"name": "hack"}).status_code == 404
    assert api_client.delete(f"/bots/{uid_a}/{bot_b}", headers=ha).status_code == 404

    # per-bot memory
    api_client.post(f"/bots/{uid_a}/{bot_a}/memory", headers=ha, json={"key": "secret", "value": "alice-mem"})
    api_client.post(f"/bots/{uid_b}/{bot_b}/memory", headers=hb, json={"key": "secret", "value": "bob-mem"})
    mem_a = api_client.get(f"/bots/{uid_a}/{bot_a}/memory", headers=ha).json()["memory"]
    mem_b = api_client.get(f"/bots/{uid_b}/{bot_b}/memory", headers=hb).json()["memory"]
    assert any(x.get("value") == "alice-mem" for x in mem_a)
    assert all(x.get("value") != "bob-mem" for x in mem_a)
    assert any(x.get("value") == "bob-mem" for x in mem_b)
    assert api_client.get(f"/bots/{uid_a}/{bot_b}/memory", headers=ha).status_code == 404

    # chat history
    sa = api_client.post("/chats", headers=ha, json={"title": "alice chat"}).json()["session"]["id"]
    sb = api_client.post("/chats", headers=hb, json={"title": "bob chat"}).json()["session"]["id"]
    api_client.post(f"/chats/{uid_a}/{sa}/messages", headers=ha, json={"role": "user", "content": "hello from alice"})
    api_client.post(f"/chats/{uid_b}/{sb}/messages", headers=hb, json={"role": "user", "content": "hello from bob"})
    chats_a = api_client.get("/chats", headers=ha, params={"bot_id": ""}).json()["sessions"]
    chats_b = api_client.get("/chats", headers=hb, params={"bot_id": ""}).json()["sessions"]
    assert {c["id"] for c in chats_a} == {sa}
    assert {c["id"] for c in chats_b} == {sb}
    bot_chats_a = api_client.get("/chats", headers=ha, params={"bot_id": bot_a}).json()["sessions"]
    bot_chats_b = api_client.get("/chats", headers=hb, params={"bot_id": bot_b}).json()["sessions"]
    assert bot_chats_a and all(c["account_id"] == uid_a for c in bot_chats_a)
    assert bot_chats_b and all(c["account_id"] == uid_b for c in bot_chats_b)
    assert api_client.get("/chats", headers=ha, params={"bot_id": bot_b}).json()["sessions"] == []
    assert api_client.get(f"/chats/{uid_a}/{sb}", headers=ha).status_code == 404
    assert api_client.get(f"/chats/{uid_b}/{sb}", headers=ha).status_code == 403
    body_a = api_client.get(f"/chats/{uid_a}/{sa}", headers=ha).json()
    assert any("alice" in str(m.get("content")) for m in body_a["messages"])
    assert all("bob" not in str(m.get("content")) for m in body_a["messages"])

    # account memory
    api_client.post(f"/memory/{uid_a}", headers=ha, json={"key": "city", "value": "Yerevan"})
    api_client.post(f"/memory/{uid_b}", headers=hb, json={"key": "city", "value": "Gyumri"})
    facts_a = api_client.get("/memory", headers=ha).json()["facts"]
    facts_b = api_client.get("/memory", headers=hb).json()["facts"]
    assert any(f["value"] == "Yerevan" for f in facts_a)
    assert all(f["value"] != "Gyumri" for f in facts_a)
    assert any(f["value"] == "Gyumri" for f in facts_b)
    assert api_client.get(f"/memory/{uid_b}", headers=ha).status_code == 403

    # background tasks
    ta = api_client.post("/tasks", headers=ha, json={"kind": "chat", "payload": {"messages": [{"role": "user", "content": "a"}]}})
    tb = api_client.post("/tasks", headers=hb, json={"kind": "chat", "payload": {"messages": [{"role": "user", "content": "b"}]}})
    assert ta.status_code == 200 and tb.status_code == 200
    task_a = ta.json()["task"]["id"]
    task_b = tb.json()["task"]["id"]
    ids_a = {t["id"] for t in api_client.get("/tasks", headers=ha).json()["tasks"]}
    ids_b = {t["id"] for t in api_client.get("/tasks", headers=hb).json()["tasks"]}
    assert task_a in ids_a and task_b not in ids_a
    assert task_b in ids_b and task_a not in ids_b
    assert api_client.get(f"/tasks/{uid_a}/{task_b}", headers=ha).status_code == 404
    assert api_client.get(f"/tasks/{uid_b}/{task_b}", headers=ha).status_code == 403

    # named models
    ma = api_client.post("/photo-models", headers=ha, json={"name": "Anna", "appearance": "alice-look", "seed": 11})
    mb = api_client.post("/photo-models", headers=hb, json={"name": "Anna", "appearance": "bob-look", "seed": 22})
    assert ma.status_code == 200 and mb.status_code == 200
    mid_a = ma.json()["model"]["id"]
    mid_b = mb.json()["model"]["id"]
    api_client.post(f"/photo-models/{uid_a}/{mid_a}/refs", headers=ha, json={"image_b64": _PNG_B64})
    refs_a = api_client.get(f"/photo-models/{uid_a}/{mid_a}", headers=ha).json().get("refs") or []
    assert refs_a
    ref_a = refs_a[0]["id"]
    got_ref = api_client.get(f"/photo-models/{uid_a}/{mid_a}/refs/{ref_a}", headers=ha)
    assert got_ref.status_code == 200
    assert got_ref.content
    assert api_client.get(f"/photo-models/{uid_a}/{mid_a}/refs/{ref_a}", headers=hb).status_code == 403
    names_a = api_client.get("/photo-models", headers=ha).json()["models"]
    names_b = api_client.get("/photo-models", headers=hb).json()["models"]
    assert [m["id"] for m in names_a] == [mid_a]
    assert [m["id"] for m in names_b] == [mid_b]
    assert names_a[0]["appearance"] == "alice-look"
    assert names_b[0]["appearance"] == "bob-look"
    assert api_client.get(f"/photo-models/{uid_a}/{mid_b}", headers=ha).status_code == 404
    assert api_client.delete(f"/photo-models/{uid_a}/{mid_b}", headers=ha).status_code == 404
    resolved_a = api_client.post("/photo-models/resolve", headers=ha, json={"prompt": "фото Anna"}).json()
    resolved_b = api_client.post("/photo-models/resolve", headers=hb, json={"prompt": "фото Anna"}).json()
    assert resolved_a["matched"] and resolved_a["seed"] == 11
    assert resolved_b["matched"] and resolved_b["seed"] == 22

    # unauthenticated access denied
    assert api_client.get("/bots").status_code == 401
    assert api_client.get("/chats").status_code == 401
    assert api_client.get("/tasks").status_code == 401
    assert api_client.get("/photo-models").status_code == 401
