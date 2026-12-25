from __future__ import annotations
import base64

from tests.conftest import register

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_PNG_B64 = base64.b64encode(_PNG).decode()
_PNG2_B64 = base64.b64encode(_PNG + b"\x00").decode()


def test_bot_avatar_upload_fetch_delete(api_client):
    user = register(api_client, "avatar-owner@example.com", name="Owner")
    headers = user["headers"]
    uid = user["user_id"]
    bot_id = api_client.post("/bots", headers=headers, json={"name": "PhotoBot"}).json()["bot"]["bot_id"]

    listed = api_client.get("/bots", headers=headers).json()["bots"]
    assert listed[0]["has_avatar"] is False
    assert api_client.get(f"/bots/{uid}/{bot_id}/avatar", headers=headers).status_code == 404

    up = api_client.post(
        f"/bots/{uid}/{bot_id}/avatar",
        headers=headers,
        json={"image_b64": "data:image/png;base64," + _PNG_B64},
    )
    assert up.status_code == 200, up.text
    assert up.json()["has_avatar"] is True

    meta = api_client.get(f"/bots/{uid}/{bot_id}", headers=headers).json()
    assert meta["has_avatar"] is True
    listed = api_client.get("/bots", headers=headers).json()["bots"]
    assert listed[0]["has_avatar"] is True

    got = api_client.get(f"/bots/{uid}/{bot_id}/avatar", headers=headers)
    assert got.status_code == 200
    assert got.content == _PNG
    assert got.headers["content-type"].startswith("image/")

    replaced = api_client.post(
        f"/bots/{uid}/{bot_id}/avatar",
        headers=headers,
        json={"image_b64": _PNG2_B64},
    )
    assert replaced.status_code == 200
    got2 = api_client.get(f"/bots/{uid}/{bot_id}/avatar", headers=headers)
    assert got2.status_code == 200
    assert got2.content == _PNG + b"\x00"

    deleted = api_client.delete(f"/bots/{uid}/{bot_id}/avatar", headers=headers)
    assert deleted.status_code == 200
    assert api_client.get(f"/bots/{uid}/{bot_id}/avatar", headers=headers).status_code == 404
    assert api_client.get(f"/bots/{uid}/{bot_id}", headers=headers).json()["has_avatar"] is False


def test_bot_avatar_is_isolated_across_users(api_client):
    a = register(api_client, "avatar-alice@example.com", name="Alice")
    b = register(api_client, "avatar-bob@example.com", name="Bob")
    ha, hb = a["headers"], b["headers"]
    uid_a, uid_b = a["user_id"], b["user_id"]
    bot_a = api_client.post("/bots", headers=ha, json={"name": "AlicePhoto"}).json()["bot"]["bot_id"]
    bot_b = api_client.post("/bots", headers=hb, json={"name": "BobPhoto"}).json()["bot"]["bot_id"]

    assert api_client.post(
        f"/bots/{uid_a}/{bot_a}/avatar",
        headers=ha,
        json={"image_b64": _PNG_B64},
    ).status_code == 200

    assert api_client.get(f"/bots/{uid_a}/{bot_a}/avatar", headers=hb).status_code == 403
    assert api_client.get(f"/bots/{uid_b}/{bot_a}/avatar", headers=hb).status_code == 404
    assert api_client.post(
        f"/bots/{uid_a}/{bot_a}/avatar",
        headers=hb,
        json={"image_b64": _PNG2_B64},
    ).status_code == 403
    assert api_client.post(
        f"/bots/{uid_b}/{bot_a}/avatar",
        headers=hb,
        json={"image_b64": _PNG2_B64},
    ).status_code == 404
    assert api_client.delete(f"/bots/{uid_a}/{bot_a}/avatar", headers=hb).status_code == 403
    assert api_client.delete(f"/bots/{uid_b}/{bot_a}/avatar", headers=hb).status_code == 404

    still = api_client.get(f"/bots/{uid_a}/{bot_a}/avatar", headers=ha)
    assert still.status_code == 200
    assert still.content == _PNG
    assert api_client.get("/bots", headers=hb).json()["bots"][0]["bot_id"] == bot_b
    assert api_client.get("/bots", headers=hb).json()["bots"][0]["has_avatar"] is False
    assert api_client.get(f"/bots/{uid_a}/{bot_a}/avatar").status_code == 401
