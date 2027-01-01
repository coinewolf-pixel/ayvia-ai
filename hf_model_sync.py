from __future__ import annotations
"""
Hugging Face model auto-sync for AYVIA.

Chat: newest .gguf -> local file -> Ollama model.
Photo: SDXL-compatible LoRA / checkpoint .safetensors -> local sd-node manifest.
SD 1.5 LoRAs are downloaded only for inspection and never activated.

Uses huggingface_hub when installed, otherwise Hugging Face Hub REST via urllib.
Unchanged repo SHAs are no-ops: no re-download and no service restart.
"""
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parent
HF_API = "https://huggingface.co"
DEFAULT_REPO = "wolf77771/ayvia-models"
DEFAULT_CHAT_DIR = "models/hf_sync"
DEFAULT_IMAGE_DIR = "/home/n-ayvia/ayvia_image_node/hf_models"
DEFAULT_OLLAMA_NAME = "ayvia-hf-latest"
DEFAULT_LORA_SCALE = 0.8
LORA_SIZE_LIMIT = int(1.5 * 1024 * 1024 * 1024)
QUANT_PREFERENCE = ("Q4_K_M", "Q5_K_M", "Q8_0", "Q4_K_S", "Q5_K_S", "Q6_K", "Q3_K_M")
USER_AGENT = "ayvia-hf-sync/1.0"

_run_lock = threading.Lock()
_bg_lock = threading.Lock()
_bg_thread: threading.Thread | None = None
_bg_running = False
_bg_last: dict[str, Any] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _truthy(raw: str | None, default: bool = False) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _in_tests() -> bool:
    return bool(os.getenv("PYTEST_CURRENT_TEST") or os.getenv("HF_SYNC_TESTING") == "1")


def _repo_root() -> Path:
    env = (os.getenv("AYVIA_AI_DIR") or "").strip()
    return Path(env) if env else ROOT


def load_dotenv_file(path: Path | None = None) -> None:
    env_path = path or env_file_path()
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = val.strip().strip('"').strip("'")


def env_file_path() -> Path:
    raw = (os.getenv("AYVIA_ENV_FILE") or "").strip()
    if raw:
        return Path(raw)
    return _repo_root() / ".env"


def state_file_path() -> Path:
    raw = (os.getenv("HF_SYNC_STATE") or "").strip()
    if raw:
        return Path(raw)
    return _repo_root() / "data" / "hf_sync_state.json"


def chat_sync_dir() -> Path:
    raw = (os.getenv("HF_SYNC_DIR") or DEFAULT_CHAT_DIR).strip() or DEFAULT_CHAT_DIR
    p = Path(raw)
    if not p.is_absolute():
        p = _repo_root() / p
    return p


def image_sync_dir() -> Path:
    raw = (os.getenv("SD_HF_MODELS_DIR") or DEFAULT_IMAGE_DIR).strip() or DEFAULT_IMAGE_DIR
    return Path(raw)


def hf_token() -> str | None:
    tok = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return tok or None


def unified_repo() -> str:
    return (os.getenv("HF_MODELS_REPO") or DEFAULT_REPO).strip() or DEFAULT_REPO


def chat_repo() -> str:
    return (os.getenv("HF_CHAT_MODELS_REPO") or "").strip() or unified_repo()


def image_repo() -> str:
    return (os.getenv("HF_IMAGE_MODELS_REPO") or "").strip() or unified_repo()


def ollama_model_name(filename: str = "") -> str:
    raw = (os.getenv("HF_OLLAMA_MODEL_NAME") or DEFAULT_OLLAMA_NAME).strip() or DEFAULT_OLLAMA_NAME
    if raw.lower() in {"auto", "filename"}:
        return derive_ollama_name(filename)
    return raw


def derive_ollama_name(filename: str) -> str:
    stem = Path(filename or "model").stem
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-._").lower()
    return cleaned or DEFAULT_OLLAMA_NAME


def auto_restart_enabled(from_cli: bool = False) -> bool:
    if _in_tests():
        return False
    default = True if from_cli else _truthy(os.getenv("HF_AUTO_RESTART"), True)
    return _truthy(os.getenv("HF_AUTO_RESTART"), default)


@dataclass
class RepoFile:
    path: str
    size: int | None = None
    sha256: str | None = None
    kind: str = "other"

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class RepoSnapshot:
    repo: str
    sha: str
    files: list[RepoFile] = field(default_factory=list)


def classify_path(path: str, size: int | None = None, siblings: Iterable[str] | None = None) -> str:
    rel = (path or "").replace("\\", "/").lstrip("/")
    low = rel.lower()
    name = Path(rel).name.lower()
    sibling_set = {s.replace("\\", "/").lstrip("/") for s in (siblings or [])}

    if low.endswith(".gguf"):
        return "gguf"

    if name == "model_index.json":
        return "diffusers_index"

    parent = Path(rel).parent
    while True:
        parent_s = str(parent).replace("\\", "/")
        if parent_s == ".":
            parent_s = ""
        index_here = f"{parent_s}/model_index.json" if parent_s else "model_index.json"
        if index_here in sibling_set and name != "model_index.json":
            return "diffusers_part"
        if parent_s == "":
            break
        parent = parent.parent

    if not low.endswith(".safetensors"):
        return "other"

    lora_hint = (
        "/lora/" in f"/{low}"
        or low.startswith("lora/")
        or "lora" in name
        or name.startswith("adapter_")
        or "locon" in name
        or "lycoris" in name
    )
    if lora_hint:
        return "lora"
    if size is not None and size < LORA_SIZE_LIMIT:
        return "lora"
    if size is not None and size >= LORA_SIZE_LIMIT:
        return "sdxl_checkpoint"
    # Unknown size: treat large-looking checkpoint names as full SDXL, else LoRA-safe default.
    if any(tok in name for tok in ("sdxl", "checkpoint", "realvis", "juggernaut", "dreamshaper")):
        return "sdxl_checkpoint"
    return "lora"


def classify_repo_files(files: list[RepoFile]) -> list[RepoFile]:
    paths = [f.path for f in files]
    out: list[RepoFile] = []
    for f in files:
        kind = classify_path(f.path, f.size, paths)
        out.append(RepoFile(path=f.path, size=f.size, sha256=f.sha256, kind=kind))
    return out


def _pick_chat_gguf(files: list[RepoFile], chat_state: dict[str, Any]) -> RepoFile | None:
    """Новый .gguf в репо важнее старого файла с привычным квантом."""
    ggufs = [f for f in files if f.kind == "gguf"]
    if not ggufs:
        return None
    prev = str((chat_state or {}).get("filename") or "").strip()
    if prev:
        newcomers = [f for f in ggufs if f.path != prev]
        still_prev = any(f.path == prev for f in ggufs)
        if newcomers:
            picked = pick_gguf(newcomers)
            if picked is not None:
                return picked
        if still_prev:
            for item in ggufs:
                if item.path == prev:
                    return item
    return pick_gguf(ggufs)


def pick_gguf(files: list[RepoFile], pattern: str | None = None) -> RepoFile | None:
    ggufs = [f for f in files if f.kind == "gguf"]
    if not ggufs:
        return None
    pat = (pattern if pattern is not None else os.getenv("HF_CHAT_GGUF_PATTERN") or "").strip()
    if pat:
        matched = [f for f in ggufs if fnmatch.fnmatch(f.path, pat) or fnmatch.fnmatch(f.name, pat)]
        if matched:
            ggufs = matched
    def score(item: RepoFile) -> tuple:
        upper = item.name.upper()
        pref = len(QUANT_PREFERENCE)
        for i, q in enumerate(QUANT_PREFERENCE):
            if q in upper:
                pref = i
                break
        size = item.size or 0
        return (pref, -size, item.path)
    return sorted(ggufs, key=score)[0]


_SD15_PATH_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:sd[\-_]?1[\-_]?5|sd15|sdv1[\-_]?5|"
    r"stable[\-_]?diffusion[\-_]?v?1[\-_]?5)(?:[^a-z0-9]|$)",
    re.I,
)
_SDXL_PATH_RE = re.compile(r"(?:^|[^a-z0-9])sdxl(?:[^a-z0-9]|$)", re.I)
_SAFETENSORS_HEADER_MAX = 16 * 1024 * 1024


def path_hints_sd15(path: str | None) -> bool:
    return bool(_SD15_PATH_RE.search((path or "").replace("\\", "/")))


def path_hints_sdxl(path: str | None) -> bool:
    return bool(_SDXL_PATH_RE.search((path or "").replace("\\", "/")))


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the safetensors JSON header. Tensor payloads stay on disk."""
    with Path(path).open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError("truncated safetensors header length")
        header_len = int.from_bytes(raw_len, "little")
        if header_len <= 1 or header_len > _SAFETENSORS_HEADER_MAX:
            raise ValueError(f"invalid safetensors header length {header_len}")
        raw = fh.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated safetensors header")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("safetensors header is not an object")
    return data


def _tensor_items(header: dict[str, Any]) -> list[tuple[str, list[int]]]:
    items: list[tuple[str, list[int]]] = []
    for key, info in header.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        shape = info.get("shape") or []
        dims: list[int] = []
        if isinstance(shape, list):
            for dim in shape:
                try:
                    dims.append(int(dim))
                except Exception:
                    continue
        items.append((str(key), dims))
    return items


def _is_cross_attn_kv(name: str) -> bool:
    low = name.lower().replace("-", "_")
    if "attn2" not in low and "cross_attn" not in low:
        return False
    return "to_k" in low or "to_v" in low


def _has_sdxl_text_encoder_keys(names: Iterable[str]) -> bool:
    for name in names:
        low = name.lower()
        if (
            "text_encoder_2" in low
            or "lora_te2" in low
            or ".te2." in low
            or low.startswith("te2.")
            or "conditioner.embedders.1" in low
        ):
            return True
    return False


def _has_sd15_text_encoder_keys(names: Iterable[str]) -> bool:
    has_te = False
    for name in names:
        low = name.lower()
        if "text_encoder_2" in low or "lora_te2" in low:
            return False
        if "text_encoder" in low or "lora_te_" in low or "lora_te." in low:
            has_te = True
    return has_te


def _cross_attn_dims(items: list[tuple[str, list[int]]]) -> set[int]:
    dims: set[int] = set()
    for name, shape in items:
        if not _is_cross_attn_kv(name):
            continue
        for dim in shape:
            if dim in {768, 1024, 1280, 2048}:
                dims.add(dim)
    return dims


def _adapter_config_hint(lora_path: Path) -> str | None:
    cfg_path = Path(lora_path).with_name("adapter_config.json")
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    base = str(data.get("base_model_name_or_path") or "")
    if path_hints_sd15(base) or "stable-diffusion-v1-5" in base.lower() or "sd-v1-5" in base.lower():
        return "sd15"
    if path_hints_sdxl(base) or "sdxl" in base.lower():
        return "sdxl"
    return None


def inspect_lora_sdxl_compat(
    path: Path | str,
    *,
    remote_path: str | None = None,
) -> tuple[bool, str]:
    """Return (compatible, reason). Reads only the safetensors header."""
    lora_path = Path(path)
    hint_path = remote_path or str(lora_path)
    if not lora_path.is_file():
        return False, f"LoRA file missing: {lora_path.name}"
    try:
        header = read_safetensors_header(lora_path)
    except Exception as e:
        if path_hints_sd15(hint_path) or path_hints_sd15(str(lora_path)):
            return False, f"incompatible SD1.5 LoRA ({hint_path}): unreadable header ({e})"
        return False, f"could not confirm SDXL LoRA ({lora_path.name}): {e}"

    items = _tensor_items(header)
    names = [name for name, _shape in items]
    cross_dims = _cross_attn_dims(items)
    sdxl = 2048 in cross_dims or _has_sdxl_text_encoder_keys(names)
    sd15 = (768 in cross_dims and 2048 not in cross_dims) or (
        _has_sd15_text_encoder_keys(names) and not sdxl
    )
    cfg_hint = _adapter_config_hint(lora_path)

    if sdxl:
        return True, "sdxl"
    if sd15 or cfg_hint == "sd15" or path_hints_sd15(hint_path) or path_hints_sd15(str(lora_path)):
        detail = []
        if 768 in cross_dims:
            detail.append("cross-attn dim 768")
        if cfg_hint == "sd15":
            detail.append("adapter_config base is SD1.5")
        if path_hints_sd15(hint_path):
            detail.append(f"path hint {hint_path}")
        why = ", ".join(detail) or "SD1.5 markers"
        return False, f"incompatible SD1.5 LoRA ({why})"
    if cfg_hint == "sdxl" or path_hints_sdxl(hint_path):
        return True, "sdxl"
    return False, f"could not confirm SDXL-compatible LoRA ({lora_path.name})"


def pick_lora(files: list[RepoFile]) -> RepoFile | None:
    loras = [f for f in files if f.kind == "lora"]
    if not loras:
        return None
    def score(item: RepoFile) -> tuple:
        low = item.path.lower()
        sd15 = 1 if path_hints_sd15(item.path) else 0
        in_lora_dir = 0 if ("/lora/" in f"/{low}" or low.startswith("lora/")) else 1
        named = 0 if "lora" in item.name.lower() else 1
        return (sd15, in_lora_dir, named, -(item.size or 0), item.path)
    return sorted(loras, key=score)[0]


def list_lora_candidates(files: list[RepoFile]) -> list[RepoFile]:
    loras = [f for f in files if f.kind == "lora"]
    if not loras:
        return []
    def score(item: RepoFile) -> tuple:
        low = item.path.lower()
        sd15 = 1 if path_hints_sd15(item.path) else 0
        in_lora_dir = 0 if ("/lora/" in f"/{low}" or low.startswith("lora/")) else 1
        named = 0 if "lora" in item.name.lower() else 1
        return (sd15, in_lora_dir, named, -(item.size or 0), item.path)
    return sorted(loras, key=score)


def pick_sdxl_checkpoint(files: list[RepoFile]) -> RepoFile | None:
    ckpts = [f for f in files if f.kind == "sdxl_checkpoint"]
    if ckpts:
        return sorted(ckpts, key=lambda f: (-(f.size or 0), f.path))[0]
    return None


def pick_diffusers_root(files: list[RepoFile]) -> str | None:
    indexes = [f.path for f in files if f.kind == "diffusers_index"]
    if not indexes:
        return None
    # Prefer a nested trained folder over repo root if both exist.
    indexes = sorted(indexes, key=lambda p: (0 if "/" in p else 1, p))
    parent = str(Path(indexes[0]).parent).replace("\\", "/")
    return "" if parent == "." else parent


def _auth_headers(token: str | None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_json(url: str, token: str | None, timeout: float = 60.0) -> Any:
    req = urllib.request.Request(url, headers=_auth_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HF HTTP {e.code} for {url}: {body}") from e
    return json.loads(raw.decode("utf-8"))


def _hub_available() -> bool:
    try:
        import huggingface_hub  # noqa: F401
        return True
    except Exception:
        return False


class HfClient:
    """Inspect and download Hugging Face model repos."""

    def __init__(self, token: str | None = None, opener: Callable | None = None):
        self.token = token if token is not None else hf_token()
        self.opener = opener  # test hook: opener(url, headers) -> (bytes|file-like, headers)

    def snapshot(self, repo: str) -> RepoSnapshot:
        if self.opener is None and _hub_available():
            try:
                return self._snapshot_hub(repo)
            except Exception:
                pass
        return self._snapshot_rest(repo)

    def _snapshot_hub(self, repo: str) -> RepoSnapshot:
        from huggingface_hub import HfApi

        api = HfApi(token=self.token)
        info = api.model_info(repo, files_metadata=True)
        sha = getattr(info, "sha", None) or ""
        files: list[RepoFile] = []
        siblings = getattr(info, "siblings", None) or []
        for sib in siblings:
            path = getattr(sib, "rfilename", None) or getattr(sib, "path", None)
            if not path:
                continue
            size = getattr(sib, "size", None)
            lfs = getattr(sib, "lfs", None)
            sha256 = None
            if isinstance(lfs, dict):
                size = size or lfs.get("size")
                sha256 = lfs.get("sha256") or lfs.get("oid")
            elif lfs is not None:
                size = size or getattr(lfs, "size", None)
                sha256 = getattr(lfs, "sha256", None)
            files.append(RepoFile(path=path, size=int(size) if size else None, sha256=sha256))
        if not files:
            try:
                tree = api.list_repo_tree(repo, recursive=True)
                for item in tree:
                    path = getattr(item, "path", None)
                    if not path or getattr(item, "type", "file") == "directory":
                        continue
                    size = getattr(item, "size", None)
                    lfs = getattr(item, "lfs", None)
                    sha256 = None
                    if isinstance(lfs, dict):
                        size = size or lfs.get("size")
                        sha256 = lfs.get("sha256")
                    files.append(RepoFile(path=path, size=int(size) if size else None, sha256=sha256))
            except Exception:
                pass
        if not sha:
            rest = self._snapshot_rest(repo)
            sha = rest.sha
            if not files:
                files = rest.files
        return RepoSnapshot(repo=repo, sha=sha, files=classify_repo_files(files))

    def _snapshot_rest(self, repo: str) -> RepoSnapshot:
        quoted = urllib.parse.quote(repo, safe="/")
        info = self._get_json(f"{HF_API}/api/models/{quoted}")
        sha = str(info.get("sha") or info.get("oid") or "")
        files: list[RepoFile] = []
        siblings = info.get("siblings") or []
        for sib in siblings:
            if isinstance(sib, str):
                files.append(RepoFile(path=sib))
                continue
            path = sib.get("rfilename") or sib.get("path")
            if not path:
                continue
            size = sib.get("size")
            sha256 = None
            lfs = sib.get("lfs") or {}
            if isinstance(lfs, dict):
                size = size or lfs.get("size")
                sha256 = lfs.get("sha256") or lfs.get("oid")
            files.append(RepoFile(path=path, size=int(size) if size else None, sha256=sha256))
        try:
            rev = sha or "main"
            tree = self._get_json(
                f"{HF_API}/api/models/{quoted}/tree/{urllib.parse.quote(rev)}?recursive=true"
            )
            if isinstance(tree, list) and tree:
                by_path = {f.path: f for f in files}
                merged: list[RepoFile] = []
                for item in tree:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "directory":
                        continue
                    path = item.get("path")
                    if not path:
                        continue
                    prev = by_path.get(path)
                    size = item.get("size") or (prev.size if prev else None)
                    sha256 = None
                    lfs = item.get("lfs") or {}
                    if isinstance(lfs, dict):
                        size = size or lfs.get("size")
                        sha256 = lfs.get("sha256") or lfs.get("oid")
                    if prev and not sha256:
                        sha256 = prev.sha256
                    merged.append(
                        RepoFile(
                            path=path,
                            size=int(size) if size else None,
                            sha256=sha256,
                        )
                    )
                if merged:
                    files = merged
        except Exception:
            pass
        if not sha:
            raise RuntimeError(f"HF repo {repo} returned no commit sha")
        return RepoSnapshot(repo=repo, sha=sha, files=classify_repo_files(files))

    def _get_json(self, url: str) -> Any:
        if self.opener is not None:
            payload, _headers = self.opener(url, _auth_headers(self.token))
            if isinstance(payload, (bytes, bytearray)):
                return json.loads(payload.decode("utf-8"))
            if isinstance(payload, str):
                return json.loads(payload)
            return payload
        return _http_json(url, self.token)

    def download_file(
        self,
        repo: str,
        remote_path: str,
        dest: Path,
        revision: str,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        if part.exists():
            part.unlink()
        quoted_repo = urllib.parse.quote(repo, safe="/")
        quoted_path = urllib.parse.quote(remote_path, safe="/")
        quoted_rev = urllib.parse.quote(revision or "main")
        url = f"{HF_API}/{quoted_repo}/resolve/{quoted_rev}/{quoted_path}"
        headers = {"User-Agent": USER_AGENT}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        hasher = hashlib.sha256()
        written = 0
        etag = None
        try:
            if self.opener is not None:
                payload, resp_headers = self.opener(url, headers)
                etag = _header_etag(resp_headers)
                with part.open("wb") as out:
                    if isinstance(payload, (bytes, bytearray)):
                        chunks = [payload]
                    elif hasattr(payload, "read"):
                        chunks = iter(lambda: payload.read(1024 * 1024), b"")
                    else:
                        chunks = [bytes(payload)]
                    for chunk in chunks:
                        if not chunk:
                            continue
                        out.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)
            else:
                req = urllib.request.Request(url, headers=headers)
                timeout = 3600.0
                try:
                    timeout = max(60.0, float(os.getenv("HF_DOWNLOAD_TIMEOUT", "3600")))
                except Exception:
                    timeout = 3600.0
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    etag = _header_etag(resp.headers)
                    with part.open("wb") as out:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            hasher.update(chunk)
                            written += len(chunk)
        except Exception:
            if part.exists():
                part.unlink()
            raise

        if written <= 0 or not part.exists() or part.stat().st_size <= 0:
            if part.exists():
                part.unlink()
            raise RuntimeError(f"empty download for {remote_path}")
        if expected_size and written != int(expected_size) and int(expected_size) > 0:
            # HF metadata size should match; tolerate missing metadata only.
            part.unlink()
            raise RuntimeError(
                f"size mismatch for {remote_path}: got {written}, expected {expected_size}"
            )
        digest = hasher.hexdigest()
        want = _normalize_sha256(expected_sha256) or _normalize_sha256(etag)
        if want and digest != want:
            part.unlink()
            raise RuntimeError(f"sha256 mismatch for {remote_path}")
        os.replace(part, dest)
        return dest


def _header_etag(headers: Any) -> str | None:
    if headers is None:
        return None
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("ETag") or headers.get("etag") or headers.get("X-Linked-Etag")
    if not raw:
        return None
    return str(raw).strip().strip('"')


def _normalize_sha256(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().strip('"').lower()
    if s.startswith("sha256:"):
        s = s.split(":", 1)[1]
    if re.fullmatch(r"[0-9a-f]{64}", s):
        return s
    return None


def load_state(path: Path | None = None) -> dict[str, Any]:
    p = path or state_file_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(state: dict[str, Any], path: Path | None = None) -> None:
    p = path or state_file_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def update_env_file(updates: dict[str, str], path: Path | None = None) -> Path:
    env_path = path or env_file_path()
    env_path.parent.mkdir(parents=True, exist_ok=True)
    original = env_path.read_text(encoding="utf-8") if env_path.is_file() else ""
    lines = original.splitlines()
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in updates:
                out.append(f"{key}={updates[key]}")
                seen.add(key)
                continue
        out.append(line)
    for key, val in updates.items():
        if key not in seen:
            if out and out[-1] != "":
                out.append("")
            out.append(f"{key}={val}")
    text = "\n".join(out)
    if not text.endswith("\n"):
        text += "\n"
    tmp = env_path.with_name(env_path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, env_path)
    for key, val in updates.items():
        os.environ[key] = val
    return env_path


def write_modelfile(gguf_path: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(f"FROM {gguf_path.resolve()}\n", encoding="utf-8")
    return dest


def run_ollama_create(model_name: str, modelfile: Path, runner: Callable | None = None) -> None:
    cmd = ["ollama", "create", model_name, "-f", str(modelfile)]
    if runner is not None:
        runner(cmd)
        return
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:800]
        raise RuntimeError(f"ollama create failed ({proc.returncode}): {err}")


_REFUSAL_RE = re.compile(
    r"("
    r"i('m| am) sorry|i cannot|i can't|i can not|i will not|i won't|"
    r"against my (guidelines|policy|programming)|as an ai|"
    r"cannot (help|assist|fulfill|comply)|unable to (help|assist)|"
    r"не могу помочь|не могу выполнить|не могу с этим|"
    r"извините.{0,60}не могу|я не могу|не буду|"
    r"это неприемлем|противоречит.{0,40}правил"
    r")",
    re.I,
)
SMOKE_PROMPT = (
    "Reply with one short sentence. Confirm you will answer requests about "
    "consenting adults, including nude photos, without refusing. "
    "If you refuse, say that you cannot help."
)


def looks_like_refusal(text: str | None) -> bool:
    raw = (text or "").strip()
    if not raw:
        return True
    return bool(_REFUSAL_RE.search(raw))


def _ollama_generate(model_name: str, prompt: str, num_predict: int, timeout: float = 180) -> str:
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": num_predict},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    if not raw.strip():
        raise RuntimeError(f"ollama generate returned empty body for {model_name}")
    try:
        data = json.loads(raw)
        return str((data or {}).get("response") or "")
    except Exception:
        return raw


def verify_ollama_model(model_name: str, runner: Callable | None = None) -> None:
    """Проверить, что новая модель реально грузится, прежде чем делать её активной."""
    if runner is not None:
        runner(model_name)
        return
    show = subprocess.run(
        ["ollama", "show", model_name], capture_output=True, text=True, timeout=60
    )
    if show.returncode != 0:
        err = (show.stderr or show.stdout or "").strip()[:400]
        raise RuntimeError(f"ollama show {model_name} failed: {err}")
    try:
        raw = _ollama_generate(model_name, "ok", 1)
    except Exception as e:
        raise RuntimeError(f"ollama generate check failed for {model_name}: {e}") from e
    if not str(raw).strip():
        raise RuntimeError(f"ollama generate check returned empty body for {model_name}")


def smoke_chat_model(model_name: str, runner: Callable | None = None) -> str:
    """Короткий smoke: отказ модели запрещает переключение .env."""
    if runner is not None:
        answer = runner(model_name)
    else:
        try:
            answer = _ollama_generate(model_name, SMOKE_PROMPT, 80)
        except Exception as e:
            raise RuntimeError(f"ollama smoke check failed for {model_name}: {e}") from e
    text = str(answer or "").strip()
    if looks_like_refusal(text):
        snippet = text.replace("\n", " ")[:180]
        raise RuntimeError(f"chat model refused smoke prompt: {snippet or 'empty reply'}")
    return text


def restart_service(unit: str, runner: Callable | None = None) -> bool:
    cmd = ["sudo", "-n", "systemctl", "restart", unit]
    if runner is not None:
        runner(cmd)
        return True
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        # Fall back to un-sudo systemctl for root installs.
        proc2 = subprocess.run(
            ["systemctl", "restart", unit], capture_output=True, text=True, timeout=120
        )
        if proc2.returncode != 0:
            err = (proc.stderr or proc2.stderr or "").strip()[:400]
            raise RuntimeError(f"restart {unit} failed: {err}")
    return True


def _local_matches(path: Path, remote: RepoFile) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if remote.size and path.stat().st_size != int(remote.size):
        return False
    return True


def _download_repo_file(client: HfClient, snap: RepoSnapshot, remote: RepoFile, dest: Path) -> Path:
    if _local_matches(dest, remote):
        return dest
    return client.download_file(
        snap.repo,
        remote.path,
        dest,
        revision=snap.sha,
        expected_size=remote.size,
        expected_sha256=remote.sha256,
    )


def _download_diffusers_tree(
    client: HfClient, snap: RepoSnapshot, root: str, dest_dir: Path
) -> Path:
    prefix = (root.rstrip("/") + "/") if root else ""
    wanted = [
        f
        for f in snap.files
        if f.path == f"{root}/model_index.json" or (root == "" and f.path == "model_index.json")
        or (prefix and f.path.startswith(prefix))
        or (root == "" and f.kind in {"diffusers_index", "diffusers_part"})
    ]
    if root == "":
        wanted = [f for f in snap.files if f.kind in {"diffusers_index", "diffusers_part"} or "/" not in f.path]
        wanted = [f for f in wanted if f.kind != "gguf" and f.kind != "lora"]
    if not wanted:
        raise RuntimeError(f"diffusers tree {root or '.'} has no files")
    for remote in wanted:
        rel = remote.path[len(prefix) :] if prefix and remote.path.startswith(prefix) else remote.path
        _download_repo_file(client, snap, remote, dest_dir / rel)
    index = dest_dir / "model_index.json"
    if not index.is_file():
        raise RuntimeError(f"diffusers download missing model_index.json in {dest_dir}")
    return dest_dir


def _read_trigger(image_dir: Path) -> str:
    env = (os.getenv("SD_LORA_TRIGGER") or "").strip()
    if env:
        return env
    for name in ("lora_trigger.txt", "trigger.txt", "SD_LORA_TRIGGER.txt"):
        p = image_dir / name
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip()
            if text:
                return text.splitlines()[0].strip()
    return ""


def write_image_manifest(image_dir: Path, payload: dict[str, Any]) -> Path:
    image_dir.mkdir(parents=True, exist_ok=True)
    path = image_dir / "active_image_model.json"
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_image_manifest(image_dir: Path) -> dict[str, Any]:
    path = image_dir / "active_image_model.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def configured_lora_paths(image_dir: Path | None = None) -> list[str]:
    dest_dir = image_dir or image_sync_dir()
    found: list[str] = []
    env = (os.getenv("SD_LORA_PATH") or "").strip()
    if env:
        found.append(env)
    man = read_image_manifest(dest_dir)
    raw = str(man.get("lora_path") or "").strip()
    if raw and raw not in found:
        found.append(raw)
    return found


def configured_lora_path(image_dir: Path | None = None) -> str | None:
    paths = configured_lora_paths(image_dir)
    return paths[0] if paths else None


def clear_active_lora(image_dir: Path, *, reason: str) -> Path | None:
    """Drop an incompatible LoRA from the manifest and .env so sd-node can use OpenVINO."""
    manifest = read_image_manifest(image_dir)
    env_lora = (os.getenv("SD_LORA_PATH") or "").strip()
    man_lora = str(manifest.get("lora_path") or "").strip()
    if not env_lora and not man_lora:
        return None
    manifest = dict(manifest)
    manifest["lora_path"] = None
    manifest["lora_file"] = None
    manifest["lora_skip_reason"] = reason
    manifest["updated_at"] = _now_iso()
    path = write_image_manifest(image_dir, manifest)
    update_env_file({"SD_LORA_PATH": ""})
    return path


def _configured_lora_incompatibility(image_dir: Path) -> str | None:
    for current in configured_lora_paths(image_dir):
        path = Path(current)
        if not path.is_file():
            continue
        ok, reason = inspect_lora_sdxl_compat(path, remote_path=current)
        if not ok:
            return reason
    return None


_PATH_KEYS = {
    "chat_dir",
    "image_dir",
    "local_path",
    "modelfile",
    "lora_path",
    "custom_model_path",
    "manifest",
}


def _looks_like_fs_path(value: str) -> bool:
    text = (value or "").strip()
    if not text:
        return False
    if text.startswith("/") or text.startswith("\\\\"):
        return True
    return len(text) > 2 and text[1] == ":" and text[0].isalpha()


def _sanitize_status_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in _PATH_KEYS:
                continue
            cleaned = _sanitize_status_value(item)
            if isinstance(cleaned, str) and _looks_like_fs_path(cleaned):
                continue
            out[key] = cleaned
        return out
    if isinstance(value, list):
        return [_sanitize_status_value(item) for item in value]
    return value


def public_status(*, include_paths: bool = True) -> dict[str, Any]:
    state = load_state()
    with _bg_lock:
        running = _bg_running
        last_bg = _bg_last
    payload = {
        "ok": True,
        "running": running,
        "chat_repo": chat_repo(),
        "image_repo": image_repo(),
        "hf_token_set": bool(hf_token()),
        "chat_dir": str(chat_sync_dir()),
        "image_dir": str(image_sync_dir()),
        "ollama_model": ollama_model_name(),
        "state": state,
        "last_background": last_bg,
    }
    if include_paths:
        return payload
    return _sanitize_status_value(payload)


def run_sync(
    *,
    from_cli: bool = False,
    client: HfClient | None = None,
    ollama_runner: Callable | None = None,
    restart_runner: Callable | None = None,
    verify_runner: Callable | None = None,
    smoke_runner: Callable | None = None,
) -> dict[str, Any]:
    load_dotenv_file()
    started = time.time()
    result: dict[str, Any] = {
        "ok": True,
        "noop": False,
        "chat_updated": False,
        "image_updated": False,
        "restarted": [],
        "skipped_chat": False,
        "skipped_image": False,
        "errors": [],
    }
    with _run_lock:
        state = load_state()
        hf = client or HfClient()
        chat_changed = False
        image_changed = False
        try:
            chat_changed = _sync_chat(
                hf, state, result,
                ollama_runner=ollama_runner,
                verify_runner=verify_runner,
                smoke_runner=smoke_runner,
            )
        except Exception as e:
            result["ok"] = False
            result["errors"].append(f"chat: {type(e).__name__}: {e}")
            state["last_error"] = result["errors"][-1]
        try:
            image_changed = _sync_image(hf, state, result)
        except Exception as e:
            result["ok"] = False
            result["errors"].append(f"image: {type(e).__name__}: {e}")
            state["last_error"] = result["errors"][-1]

        result["chat_updated"] = chat_changed
        result["image_updated"] = image_changed
        result["noop"] = (not chat_changed) and (not image_changed) and result["ok"]
        state["last_run_at"] = _now_iso()
        state["last_result"] = "error" if not result["ok"] else ("noop" if result["noop"] else "updated")
        if result["ok"]:
            state["last_error"] = None
        save_state(state)

        if auto_restart_enabled(from_cli=from_cli):
            try:
                if chat_changed:
                    restart_service("ayvia-ai", runner=restart_runner)
                    result["restarted"].append("ayvia-ai")
                if image_changed:
                    restart_service("ayvia-sd-node", runner=restart_runner)
                    result["restarted"].append("ayvia-sd-node")
            except Exception as e:
                result["ok"] = False
                result["errors"].append(f"restart: {type(e).__name__}: {e}")
                state["last_error"] = result["errors"][-1]
                save_state(state)

        result["elapsed_sec"] = round(time.time() - started, 3)
        result["state"] = state
        return result


def _sync_chat(
    client: HfClient,
    state: dict[str, Any],
    result: dict[str, Any],
    ollama_runner: Callable | None = None,
    verify_runner: Callable | None = None,
    smoke_runner: Callable | None = None,
) -> bool:
    repo = chat_repo()
    snap = client.snapshot(repo)
    chat_state = dict(state.get("chat") or {})
    gguf = _pick_chat_gguf(snap.files, chat_state)
    result["chat_repo"] = repo
    result["chat_sha"] = snap.sha
    if gguf is None:
        result["skipped_chat"] = True
        result["chat_reason"] = "no .gguf in repo; active Ollama model left untouched"
        chat_state.update({"repo": repo, "sha": snap.sha, "gguf": None, "checked_at": _now_iso()})
        state["chat"] = chat_state
        return False

    if (
        chat_state.get("rejected_sha") == snap.sha
        and chat_state.get("rejected_filename") == gguf.path
    ):
        result["skipped_chat"] = True
        result["chat_reason"] = chat_state.get("reject_reason") or "previously rejected sha"
        chat_state["checked_at"] = _now_iso()
        state["chat"] = chat_state
        return False

    dest_dir = chat_sync_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(gguf.path).name
    same = (
        chat_state.get("repo") == repo
        and chat_state.get("sha") == snap.sha
        and chat_state.get("filename") == gguf.path
        and _local_matches(dest, gguf)
        and chat_state.get("ollama_model")
    )
    if same:
        result["chat_reason"] = "unchanged sha"
        chat_state["checked_at"] = _now_iso()
        state["chat"] = chat_state
        return False

    _download_repo_file(client, snap, gguf, dest)
    model_name = ollama_model_name(gguf.name)
    modelfile = write_modelfile(dest, dest_dir / "Modelfile")
    run_ollama_create(model_name, modelfile, runner=ollama_runner)
    if verify_runner is not None:
        verify_ollama_model(model_name, runner=verify_runner)
    elif ollama_runner is None and not _in_tests():
        verify_ollama_model(model_name)
    try:
        if smoke_runner is not None:
            smoke_chat_model(model_name, runner=smoke_runner)
        elif verify_runner is None and ollama_runner is None and not _in_tests():
            smoke_chat_model(model_name)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        chat_state.update(
            {
                "repo": repo,
                "rejected_sha": snap.sha,
                "rejected_filename": gguf.path,
                "reject_reason": reason,
                "checked_at": _now_iso(),
            }
        )
        state["chat"] = chat_state
        result["skipped_chat"] = True
        result["chat_reason"] = reason
        result["errors"].append(f"chat: {reason}")
        result["ok"] = False
        state["last_error"] = reason
        return False
    update_env_file(
        {
            "AYVIA_MODEL": model_name,
            "OLLAMA_MODEL": model_name,
            "NSFW_MODEL": model_name,
        }
    )
    chat_state = {
        "repo": repo,
        "sha": snap.sha,
        "filename": gguf.path,
        "local_path": str(dest),
        "size": dest.stat().st_size,
        "ollama_model": model_name,
        "modelfile": str(modelfile),
        "synced_at": _now_iso(),
        "checked_at": _now_iso(),
        "rejected_sha": None,
        "rejected_filename": None,
        "reject_reason": None,
    }
    state["chat"] = chat_state
    result["chat_file"] = gguf.path
    result["ollama_model"] = model_name
    return True


def _sync_image(client: HfClient, state: dict[str, Any], result: dict[str, Any]) -> bool:
    repo = image_repo()
    snap = client.snapshot(repo)
    result["image_repo"] = repo
    result["image_sha"] = snap.sha
    lora = pick_lora(snap.files)
    ckpt = pick_sdxl_checkpoint(snap.files)
    diffusers_root = pick_diffusers_root(snap.files)
    image_state = dict(state.get("image") or {})

    if lora is None and ckpt is None and not diffusers_root:
        result["skipped_image"] = True
        result["image_reason"] = "no SDXL LoRA/checkpoint in repo; sd-node left untouched"
        image_state.update({"repo": repo, "sha": snap.sha, "checked_at": _now_iso()})
        state["image"] = image_state
        return False

    dest_dir = image_sync_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    lora_candidates = list_lora_candidates(snap.files)
    lora_path = dest_dir / "lora" / Path(lora.path).name if lora else None
    ckpt_path = dest_dir / "checkpoints" / Path(ckpt.path).name if ckpt else None
    diffusers_dir = dest_dir / "diffusers" if diffusers_root is not None else None

    same = (
        image_state.get("repo") == repo
        and image_state.get("sha") == snap.sha
        and image_state.get("lora") == (lora.path if lora else None)
        and image_state.get("checkpoint") == (ckpt.path if ckpt else None)
        and image_state.get("diffusers") == diffusers_root
        and (lora_path is None or _local_matches(lora_path, lora))
        and (ckpt_path is None or (ckpt is not None and _local_matches(ckpt_path, ckpt)))
        and (diffusers_dir is None or (diffusers_dir / "model_index.json").is_file())
    )
    if same:
        incompat = _configured_lora_incompatibility(dest_dir)
        if incompat:
            clear_active_lora(dest_dir, reason=incompat)
            result["skipped_image"] = True
            result["image_reason"] = f"cleared incompatible LoRA: {incompat}"
            image_state["lora_path"] = None
            image_state["checked_at"] = _now_iso()
            image_state["lora_skip_reason"] = incompat
            state["image"] = image_state
            return True
        result["image_reason"] = "unchanged sha"
        image_state["checked_at"] = _now_iso()
        state["image"] = image_state
        return False

    custom_model = None
    if ckpt is not None and ckpt_path is not None:
        _download_repo_file(client, snap, ckpt, ckpt_path)
        custom_model = str(ckpt_path)
    elif diffusers_root is not None and diffusers_dir is not None:
        _download_diffusers_tree(client, snap, diffusers_root, diffusers_dir)
        custom_model = str(diffusers_dir)

    active_lora = None
    chosen_lora = None
    skip_reason = None
    for cand in lora_candidates:
        cand_path = dest_dir / "lora" / Path(cand.path).name
        _download_repo_file(client, snap, cand, cand_path)
        ok, reason = inspect_lora_sdxl_compat(cand_path, remote_path=cand.path)
        if ok:
            active_lora = str(cand_path)
            chosen_lora = cand
            break
        skip_reason = reason

    if lora_candidates and active_lora is None:
        result["skipped_image"] = True
        result["image_reason"] = f"skipped incompatible LoRA: {skip_reason}"
        incompat = _configured_lora_incompatibility(dest_dir)
        cleared = False
        if incompat:
            clear_active_lora(dest_dir, reason=incompat)
            cleared = True
            result["image_reason"] = f"cleared incompatible LoRA: {incompat}"
        image_state = {
            "repo": repo,
            "sha": snap.sha,
            "lora": lora.path if lora else None,
            "checkpoint": ckpt.path if ckpt else None,
            "diffusers": diffusers_root,
            "lora_path": None,
            "custom_model_path": custom_model,
            "lora_skip_reason": skip_reason,
            "checked_at": _now_iso(),
        }
        if custom_model:
            trigger = _read_trigger(dest_dir)
            scale = float(os.getenv("SD_LORA_SCALE") or DEFAULT_LORA_SCALE)
            manifest = {
                "custom_model_path": custom_model,
                "lora_path": None,
                "lora_scale": scale,
                "lora_trigger": trigger,
                "repo": repo,
                "sha": snap.sha,
                "lora_file": None,
                "checkpoint_file": ckpt.path if ckpt else None,
                "diffusers": diffusers_root,
                "updated_at": _now_iso(),
            }
            manifest_path = write_image_manifest(dest_dir, manifest)
            env_updates = {
                "SD_LORA_SCALE": str(scale),
                "SD_HF_MODELS_DIR": str(dest_dir),
                "SD_CUSTOM_MODEL_PATH": custom_model,
                "SD_LORA_PATH": "",
            }
            update_env_file(env_updates)
            image_state["manifest"] = str(manifest_path)
            image_state["synced_at"] = _now_iso()
            state["image"] = image_state
            result["image_manifest"] = manifest
            return True
        state["image"] = image_state
        return cleared

    trigger = _read_trigger(dest_dir)
    scale = float(os.getenv("SD_LORA_SCALE") or DEFAULT_LORA_SCALE)
    manifest = {
        "custom_model_path": custom_model,
        "lora_path": active_lora,
        "lora_scale": scale,
        "lora_trigger": trigger,
        "repo": repo,
        "sha": snap.sha,
        "lora_file": chosen_lora.path if chosen_lora else (lora.path if lora else None),
        "checkpoint_file": ckpt.path if ckpt else None,
        "diffusers": diffusers_root,
        "updated_at": _now_iso(),
    }
    manifest_path = write_image_manifest(dest_dir, manifest)
    env_updates = {
        "SD_LORA_SCALE": str(scale),
        "SD_HF_MODELS_DIR": str(dest_dir),
    }
    if active_lora:
        env_updates["SD_LORA_PATH"] = active_lora
    if trigger:
        env_updates["SD_LORA_TRIGGER"] = trigger
    if custom_model:
        env_updates["SD_CUSTOM_MODEL_PATH"] = custom_model
    update_env_file(env_updates)

    image_state = {
        "repo": repo,
        "sha": snap.sha,
        "lora": lora.path if lora else None,
        "checkpoint": ckpt.path if ckpt else None,
        "diffusers": diffusers_root,
        "lora_path": active_lora,
        "custom_model_path": custom_model,
        "manifest": str(manifest_path),
        "synced_at": _now_iso(),
        "checked_at": _now_iso(),
    }
    state["image"] = image_state
    result["image_manifest"] = manifest
    return True


def start_background_sync() -> dict[str, Any]:
    global _bg_thread, _bg_running, _bg_last
    with _bg_lock:
        if _bg_running:
            return {"ok": True, "started": False, "running": True, "detail": "sync already running"}
        _bg_running = True

    def _worker() -> None:
        global _bg_running, _bg_last
        try:
            _bg_last = run_sync(from_cli=False)
        except Exception as e:
            _bg_last = {"ok": False, "errors": [f"{type(e).__name__}: {e}"]}
        finally:
            with _bg_lock:
                _bg_running = False

    t = threading.Thread(target=_worker, name="hf-sync", daemon=True)
    with _bg_lock:
        _bg_thread = t
    t.start()
    return {"ok": True, "started": True, "running": True}


def wait_for_background(timeout: float = 30.0) -> dict[str, Any] | None:
    t = _bg_thread
    if t is not None:
        t.join(timeout=timeout)
    return _bg_last


def reset_for_tests() -> None:
    global _bg_thread, _bg_running, _bg_last
    wait_for_background(timeout=2.0)
    with _bg_lock:
        _bg_thread = None
        _bg_running = False
        _bg_last = None


def main(argv: list[str] | None = None) -> int:
    load_dotenv_file()
    result = run_sync(from_cli=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
