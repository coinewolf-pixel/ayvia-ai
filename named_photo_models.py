from __future__ import annotations
"""
Именованные фото-модели / персонажи: имя, внешность, фиксированный seed,
референс-фото. Резолв по id или упоминанию имени в промпте.
"""
import base64
import os
import random
import re
from pathlib import Path

import core_store as store

_DIR = Path(__file__).resolve().parent


def _ref_root() -> Path:
    env = (os.getenv("AYVIA_PHOTO_MODELS_DIR") or "").strip()
    if env:
        return Path(env)
    import core_store as store
    return store.data_root() / "photo_models"


def _safe_account(account_id: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-]", "-", (account_id or "default").strip())[:64]
    return s or "default"


def _ref_dir(account_id: str, model_id: str) -> Path:
    p = _ref_root() / _safe_account(account_id) / model_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _row_to_model(row: dict, with_refs: bool = True) -> dict:
    out = {
        "id": row["id"],
        "account_id": row["account_id"],
        "name": row["name"],
        "description": row.get("description") or "",
        "appearance": row.get("appearance") or "",
        "seed": int(row["seed"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "refs": [],
    }
    if with_refs:
        out["refs"] = list_refs(row["id"])
    return out


def list_models(account_id: str) -> list[dict]:
    store.init()
    acc = (account_id or "default").strip() or "default"
    rows = store.query(
        "SELECT * FROM photo_models WHERE account_id=? ORDER BY updated_at DESC",
        (acc,),
    )
    return [_row_to_model(r, with_refs=True) for r in rows]


def get_model(account_id: str, model_id: str) -> dict:
    store.init()
    acc = (account_id or "default").strip() or "default"
    row = store.query_one(
        "SELECT * FROM photo_models WHERE id=? AND account_id=?",
        (model_id, acc),
    )
    if not row:
        raise KeyError("photo model not found")
    return _row_to_model(row, with_refs=True)


def find_by_name(account_id: str, name: str) -> dict | None:
    store.init()
    acc = (account_id or "default").strip() or "default"
    needle = (name or "").strip()
    if not needle:
        return None
    rows = store.query(
        "SELECT * FROM photo_models WHERE account_id=?",
        (acc,),
    )
    low = needle.lower()
    for r in rows:
        if (r.get("name") or "").strip().lower() == low:
            return _row_to_model(r, with_refs=True)
    return None


def create_model(
    account_id: str,
    name: str,
    description: str = "",
    appearance: str = "",
    seed: int | None = None,
) -> dict:
    store.init()
    acc = (account_id or "default").strip() or "default"
    nm = (name or "").strip()[:80]
    if not nm:
        raise ValueError("нужно имя модели")
    if find_by_name(acc, nm):
        raise ValueError("модель с таким именем уже есть")
    mid = store.new_id(14)
    ts = store.now()
    sd = int(seed) if seed is not None else random.randint(1, 2_147_483_646)
    store.execute(
        "INSERT INTO photo_models "
        "(id, account_id, name, description, appearance, seed, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (mid, acc, nm, (description or "")[:1000], (appearance or "")[:2000], sd, ts, ts),
    )
    return get_model(acc, mid)


def update_model(account_id: str, model_id: str, **kwargs) -> dict:
    cur = get_model(account_id, model_id)
    name = kwargs.get("name")
    if name is not None:
        nm = str(name).strip()[:80]
        if not nm:
            raise ValueError("пустое имя")
        other = find_by_name(account_id, nm)
        if other and other["id"] != model_id:
            raise ValueError("модель с таким именем уже есть")
        cur["name"] = nm
    if kwargs.get("description") is not None:
        cur["description"] = str(kwargs["description"])[:1000]
    if kwargs.get("appearance") is not None:
        cur["appearance"] = str(kwargs["appearance"])[:2000]
    if kwargs.get("seed") is not None:
        cur["seed"] = int(kwargs["seed"])
    store.execute(
        "UPDATE photo_models SET name=?, description=?, appearance=?, seed=?, updated_at=? "
        "WHERE id=? AND account_id=?",
        (
            cur["name"], cur["description"], cur["appearance"], int(cur["seed"]),
            store.now(), model_id, (account_id or "default").strip() or "default",
        ),
    )
    return get_model(account_id, model_id)


def delete_model(account_id: str, model_id: str) -> bool:
    try:
        get_model(account_id, model_id)
    except KeyError:
        return False
    refs = list_refs(model_id)
    for r in refs:
        try:
            Path(r["path"]).unlink(missing_ok=True)
        except Exception:
            pass
    store.execute("DELETE FROM photo_model_refs WHERE model_id=?", (model_id,))
    store.execute(
        "DELETE FROM photo_models WHERE id=? AND account_id=?",
        (model_id, (account_id or "default").strip() or "default"),
    )
    return True


def _decode_image(image_b64: str) -> tuple[bytes, str]:
    raw = (image_b64 or "").strip()
    mime = "image/png"
    if raw.startswith("data:") and "," in raw:
        header, raw = raw.split(",", 1)
        if "image/jpeg" in header or "image/jpg" in header:
            mime = "image/jpeg"
        elif "image/webp" in header:
            mime = "image/webp"
    data = base64.b64decode(raw)
    if len(data) < 32:
        raise ValueError("пустое изображение")
    if len(data) > 12_000_000:
        raise ValueError("слишком большое изображение")
    return data, mime


def add_ref(account_id: str, model_id: str, image_b64: str) -> dict:
    model = get_model(account_id, model_id)
    data, mime = _decode_image(image_b64)
    rid = store.new_id(12)
    ext = ".jpg" if mime == "image/jpeg" else ".png"
    path = _ref_dir(account_id, model_id) / f"{rid}{ext}"
    path.write_bytes(data)
    store.execute(
        "INSERT INTO photo_model_refs (id, model_id, path, mime, created_at) VALUES (?,?,?,?,?)",
        (rid, model_id, str(path), mime, store.now()),
    )
    store.execute(
        "UPDATE photo_models SET updated_at=? WHERE id=?",
        (store.now(), model_id),
    )
    return {"id": rid, "model_id": model["id"], "mime": mime, "path": str(path)}


def list_refs(model_id: str) -> list[dict]:
    store.init()
    rows = store.query(
        "SELECT id, model_id, path, mime, created_at FROM photo_model_refs "
        "WHERE model_id=? ORDER BY created_at ASC",
        (model_id,),
    )
    out = []
    for r in rows:
        item = dict(r)
        p = Path(r["path"])
        item["exists"] = p.is_file()
        out.append(item)
    return out


def get_ref(account_id: str, model_id: str, ref_id: str) -> dict:
    get_model(account_id, model_id)
    row = store.query_one(
        "SELECT id, model_id, path, mime, created_at FROM photo_model_refs "
        "WHERE id=? AND model_id=?",
        (ref_id, model_id),
    )
    if not row:
        raise KeyError("ref not found")
    item = dict(row)
    item["exists"] = Path(row["path"]).is_file()
    return item


def delete_ref(account_id: str, model_id: str, ref_id: str) -> bool:
    get_model(account_id, model_id)
    row = store.query_one(
        "SELECT * FROM photo_model_refs WHERE id=? AND model_id=?",
        (ref_id, model_id),
    )
    if not row:
        return False
    try:
        Path(row["path"]).unlink(missing_ok=True)
    except Exception:
        pass
    store.execute("DELETE FROM photo_model_refs WHERE id=?", (ref_id,))
    return True


def ref_b64(model_id: str) -> str | None:
    refs = list_refs(model_id)
    for r in refs:
        p = Path(r["path"])
        if p.is_file():
            return base64.b64encode(p.read_bytes()).decode()
    return None


def _name_mentioned(prompt: str, name: str) -> bool:
    n = (name or "").strip()
    if len(n) < 2:
        return False
    pat = r"(?<!\w)" + re.escape(n) + r"(?!\w)"
    return bool(re.search(pat, prompt or "", flags=re.I))


def resolve_for_prompt(
    account_id: str,
    prompt: str,
    photo_model_id: str | None = None,
) -> dict | None:
    """Найти модель по id или по имени в тексте. Вернуть профиль для sd-node."""
    acc = (account_id or "default").strip() or "default"
    model = None
    if photo_model_id:
        try:
            model = get_model(acc, photo_model_id)
        except KeyError:
            model = None
    if model is None:
        models = list_models(acc)
        # длинные имена первыми, чтобы «Anna Maria» не проиграла «Anna»
        models.sort(key=lambda m: len(m.get("name") or ""), reverse=True)
        for m in models:
            if _name_mentioned(prompt, m.get("name") or ""):
                model = m
                break
    if not model:
        return None
    appearance = (model.get("appearance") or "").strip()
    description = (model.get("description") or "").strip()
    bits = [prompt.strip()]
    ident = f"same person named {model['name']}"
    if appearance:
        ident += f", {appearance}"
    if description:
        ident += f", {description}"
    ident += ", consistent face, consistent identity, same facial features"
    bits.append(ident)
    ref = ref_b64(model["id"])
    return {
        "model": model,
        "prompt": ". ".join(b for b in bits if b),
        "seed": int(model["seed"]),
        "reference_b64": ref,
        "use_edit": bool(ref),
        "name": model["name"],
    }
