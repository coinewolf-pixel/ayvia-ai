from __future__ import annotations
import base64

import named_photo_models as npm

# 1x1 PNG
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_named_model_crud_and_prompt_resolution(iso_env):
    uid = "user_models"
    m = npm.create_model(uid, "Anna", description="актриса", appearance="рыжие волосы, зелёные глаза", seed=424242)
    assert m["name"] == "Anna"
    assert m["seed"] == 424242
    listed = npm.list_models(uid)
    assert any(x["id"] == m["id"] for x in listed)

    npm.add_ref(uid, m["id"], base64.b64encode(_PNG).decode())
    hit = npm.resolve_for_prompt(uid, "сделай фото Anna в кафе")
    assert hit is not None
    assert hit["name"] == "Anna"
    assert hit["seed"] == 424242
    assert hit["use_edit"] is True
    assert hit["reference_b64"]
    assert "рыжие волосы" in hit["prompt"]
    assert "consistent identity" in hit["prompt"]

    by_id = npm.resolve_for_prompt(uid, "портрет на улице", photo_model_id=m["id"])
    assert by_id and by_id["model"]["id"] == m["id"]

    miss = npm.resolve_for_prompt(uid, "просто пейзаж")
    assert miss is None

    npm.update_model(uid, m["id"], appearance="короткие рыжие волосы")
    again = npm.get_model(uid, m["id"])
    assert "короткие" in again["appearance"]
    refs = npm.list_refs(m["id"])
    assert refs and refs[0]["exists"]
    fetched = npm.get_ref(uid, m["id"], refs[0]["id"])
    assert fetched["id"] == refs[0]["id"]
    assert npm.delete_model(uid, m["id"]) is True
    assert npm.list_models(uid) == []
