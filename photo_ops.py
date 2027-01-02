"""Local photo edits for AYVIA chat: coloring pages, text overlay, face-safe add-object."""
from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

CV2_MISSING_RU = "для раскрасок установите opencv-python-headless"


def _cv2_np():
    """Load OpenCV/numpy only inside photo-ops that need them."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(CV2_MISSING_RU) from exc
    return cv2, np


ROOT = Path(__file__).resolve().parent
FONT_DIR = ROOT / "assets" / "fonts"
YUNET_PATH = ROOT / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
PRINT_SIDE = 2200

DETAIL_PRESETS = {
    "simple": dict(
        work=1100, k=5, min_frac=0.012, line=5, flatten=2, keep_bg=False,
        speckle=28, close=2,
    ),
    "normal": dict(
        work=1280, k=7, min_frac=0.0065, line=4, flatten=1, keep_bg=True,
        speckle=18, close=2,
    ),
    "detailed": dict(
        work=1460, k=9, min_frac=0.0034, line=3, flatten=1, keep_bg=True,
        speckle=12, close=1,
    ),
}

_ARMENIAN_RE = re.compile(r"[\u0530-\u058F\uFB13-\uFB17]")
_COLORING_RE = re.compile(
    r"("
    r"раскраск|раскрась|раскрасить|контурн|лайн[- ]?арт|line[- ]?art|"
    r"coloring\s*page|colouring\s*page|coloring\s*book|"
    r"raskras\w*|razkras\w*|raskrask\w*|контур|"
    r"ներկիր|նկարիր|գունավորիր|ռասկրասկ|"
    r"nerkir|nkarner|gunavorir"
    r")",
    re.I,
)
_TEXT_RE = re.compile(
    r"("
    r"напиши|написать|надпись|подпиши|"
    r"napishi|napisat|nadpis|"
    r"գրիր|գրել|մակագր|"
    r"grir|grel|"
    r"write\s+(this|that|the\s+text|on)|put\s+text|caption"
    r")",
    re.I,
)
_ADD_RE = re.compile(
    r"("
    r"добав|добавь|добавить|"
    r"dobav\w*|dabav\w*|"
    r"ավելացրու|ավելացնել|"
    r"avelacr\w*|avelatsr\w*|"
    r"\badd\b|\bput\b.+\b(on|onto|in)\b"
    r")",
    re.I,
)
_POS_TOP = re.compile(r"(сверху|вверху|наверху|top|վերև|verev|verevi)", re.I)
_POS_CENTER = re.compile(r"(в\s*центре|посередине|center|կենտրոն|kentron)", re.I)
_POS_BOTTOM = re.compile(r"(снизу|внизу|bottom|ներքև|nerqev)", re.I)
_DETAIL_SIMPLE = re.compile(r"(прост\w*|simple|հեշտ|hesht|для\s+малыш)", re.I)
_DETAIL_DETAILED = re.compile(r"(детал\w*|подробн\w*|detailed|մանրամասն|manramasn)", re.I)
_QUOTED = re.compile(r"[«\"“„'](.+?)[»\"”']", re.S)


def _as_bgr(image_input: Any) -> np.ndarray:
    cv2, np = _cv2_np()
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr.copy()
    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if isinstance(image_input, (bytes, bytearray)):
        data = bytes(image_input)
    elif isinstance(image_input, (str, Path)):
        s = str(image_input)
        if s.startswith("data:image") or (len(s) > 80 and "/" not in s[:40] and "\\" not in s[:40]):
            raw = s.split(",", 1)[-1]
            data = base64.b64decode(raw)
        elif Path(s).is_file():
            data = Path(s).read_bytes()
        else:
            raw = s.split(",", 1)[-1]
            data = base64.b64decode(raw)
    else:
        raise ValueError("unsupported image input")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode image")
    return bgr


def _encode_png(bgr: np.ndarray) -> dict:
    cv2, np = _cv2_np()
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    raw = buf.tobytes()
    return {
        "image_b64": base64.b64encode(raw).decode("ascii"),
        "mime": "image/png",
        "type": "image",
        "bytes": raw,
    }


def _resize_max(bgr: np.ndarray, side: int) -> np.ndarray:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    scale = side / float(max(h, w))
    if abs(scale - 1.0) < 0.02:
        return bgr
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(
        bgr,
        (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
        interpolation=interp,
    )


def _flatten(bgr: np.ndarray, strength: int) -> np.ndarray:
    cv2, np = _cv2_np()
    x = bgr
    try:
        x = cv2.edgePreservingFilter(
            x, flags=1, sigma_s=48 + 18 * strength, sigma_r=0.28 + 0.08 * strength
        )
    except Exception:
        pass
    for i in range(1 + int(strength)):
        x = cv2.bilateralFilter(x, 9, 62 - 6 * i, 62 - 6 * i)
    if strength >= 1:
        x = cv2.pyrMeanShiftFiltering(x, 16 + 2 * strength, 30 + 4 * strength, maxLevel=1)
        x = cv2.bilateralFilter(x, 7, 32, 32)
    return x


def _yunet(bgr: np.ndarray, score: float = 0.45) -> list:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    if not YUNET_PATH.is_file():
        return []
    det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (w, h), score, 0.3, 5000)
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    return [] if faces is None else list(faces)


def _valid_face(face: np.ndarray, w: int, h: int) -> bool:
    cv2, np = _cv2_np()
    score = float(face[14])
    x, y, fw, fh = [float(v) for v in face[:4]]
    if fw < 36 or fh < 36:
        return False
    lms = face[4:14].reshape(5, 2)
    le, re, nose, lm, rm = lms
    eye_dist = float(np.linalg.norm(re - le))
    if not (0.36 * fw <= eye_dist <= 0.64 * fw):
        return False
    if abs(float(le[1] - re[1])) > 0.22 * fh:
        return False
    mid = 0.5 * (le + re)
    if abs(float(nose[0] - mid[0])) > 0.13 * fw:
        return False
    eye_y = 0.5 * (le[1] + re[1])
    if not (eye_y < nose[1] < min(lm[1], rm[1]) + 0.10 * fh):
        return False
    if nose[1] - eye_y < 0.08 * fh:
        return False
    geom_ok = (
        0.40 <= (eye_dist / fw) <= 0.58
        and abs(float(nose[0] - mid[0])) <= 0.10 * fw
    )
    if score < 0.62:
        return False
    if score < 0.72 and not geom_ok:
        return False
    if x + fw < 8 or y + fh < 8 or x > w - 8 or y > h - 8:
        return False
    return True


def detect_faces(bgr: np.ndarray) -> list[dict]:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    found: list[np.ndarray] = []
    scales = [1.0]
    if max(h, w) > 700:
        scales.append(640 / float(max(h, w)))
    if max(h, w) > 1100:
        scales.append(960 / float(max(h, w)))
    for s in scales:
        view = bgr if abs(s - 1.0) < 0.02 else cv2.resize(
            bgr,
            (max(8, int(round(w * s))), max(8, int(round(h * s)))),
            interpolation=cv2.INTER_AREA,
        )
        for face in _yunet(view, 0.45):
            ff = np.array(face, dtype=np.float32)
            ff[:14] = ff[:14] / s
            if _valid_face(ff, w, h):
                found.append(ff)
    found.sort(key=lambda f: float(f[14]), reverse=True)
    kept: list[np.ndarray] = []
    for face in found:
        x, y, fw, fh = face[:4]
        box = (x, y, x + fw, y + fh)
        overlap = False
        for other in kept:
            gx, gy, gw, gh = other[:4]
            ix0, iy0 = max(box[0], gx), max(box[1], gy)
            ix1, iy1 = min(box[2], gx + gw), min(box[3], gy + gh)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = fw * fh + gw * gh - inter
            contained = inter / max(1.0, min(fw * fh, gw * gh)) > 0.55
            if (union > 0 and inter / union > 0.35) or contained:
                overlap = True
                break
        if not overlap:
            kept.append(face)
    if kept:
        max_area = max(float(f[2] * f[3]) for f in kept)
        kept = [f for f in kept if float(f[2] * f[3]) >= 0.28 * max_area]
    out = []
    for face in kept:
        x, y, fw, fh = [int(v) for v in face[:4]]
        out.append({
            "box": (max(0, x), max(0, y), min(w, x + int(fw)), min(h, y + int(fh))),
            "lms": face[4:14].reshape(5, 2),
            "score": float(face[14]),
        })
    return out


def _remove_small(ink: np.ndarray, min_area: int, min_span: int = 0, keep_compact: bool = False) -> np.ndarray:
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    out = np.zeros_like(ink, np.uint8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        span = max(ww, hh)
        compact = (
            keep_compact
            and area >= 8
            and min(ww, hh) >= 3
            and max(ww, hh) / max(1, min(ww, hh)) <= 2.4
        )
        if area >= min_area or (min_span and span >= min_span) or compact:
            out[cc == i] = 1
    return out


def _edge_density(bgr: np.ndarray) -> float:
    cv2, np = _cv2_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.1), 50, 140)
    return float((edges > 0).mean())


def _border_std(bgr: np.ndarray) -> float:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    band = max(6, min(h, w) // 22)
    pix = np.concatenate(
        [
            bgr[:band].reshape(-1, 3),
            bgr[-band:].reshape(-1, 3),
            bgr[:, :band].reshape(-1, 3),
            bgr[:, -band:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    return float(pix.std(axis=0).mean())


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    cv2, np = _cv2_np()
    h, w = mask.shape
    inv = (1 - (mask > 0).astype(np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    out = (mask > 0).astype(np.uint8)
    for i in range(1, n):
        x, y, ww, hh, _area = stats[i]
        if not (x <= 0 or y <= 0 or x + ww >= w - 1 or y + hh >= h - 1):
            out[cc == i] = 1
    return out


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    return (cc == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)


def _smooth_mask(mask: np.ndarray, sigma: float = 3.2) -> np.ndarray:
    cv2, np = _cv2_np()
    blur = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), sigma)
    out = (blur >= 0.48).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=1)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    filled = _fill_holes(out)
    return filled


def _mask_score(mask: np.ndarray | None) -> float:
    cv2, np = _cv2_np()
    if mask is None:
        return 0.0
    h, w = mask.shape
    fill = float(mask.mean())
    if fill < 0.06 or fill > 0.88:
        return 0.0
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return 0.0
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    solidity = float(mask.sum()) / float(max(1, bw * bh))
    band = max(4, min(h, w) // 28)
    border = np.concatenate(
        [mask[:band].ravel(), mask[-band:].ravel(), mask[:, :band].ravel(), mask[:, -band:].ravel()]
    )
    border_fg = float(border.mean())
    touches = int(x0 <= 1) + int(y0 <= 1) + int(x1 >= w - 2) + int(y1 >= h - 2)
    quality = solidity * min(1.0, fill / 0.12) * (1.0 - min(1.0, border_fg / 0.42))
    if touches >= 3:
        quality *= 0.40
    if bw > 0.96 * w and bh > 0.96 * h:
        quality *= 0.2
    contours, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        hull = cv2.arcLength(cv2.convexHull(cnt), True)
        if peri > 1:
            quality *= min(1.0, (hull / peri) * 1.25)
    return float(quality)


def _chroma_mask(bgr: np.ndarray) -> np.ndarray | None:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = max(6, min(h, w) // 22)
    border = np.concatenate(
        [
            lab[:band].reshape(-1, 3),
            lab[-band:].reshape(-1, 3),
            lab[:, :band].reshape(-1, 3),
            lab[:, -band:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab[:, :, 1:] - bg[1:], axis=2) + 0.30 * np.abs(lab[:, :, 0] - bg[0])
    border_dist = np.concatenate(
        [dist[:band].ravel(), dist[-band:].ravel(), dist[:, :band].ravel(), dist[:, -band:].ravel()]
    )
    thr = max(7.5, float(np.percentile(border_dist, 86)) + 4.5)
    mask = (dist >= thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = _largest_component(mask)
    if mask is None:
        return None
    return _fill_holes(mask)


def _sat_mask(bgr: np.ndarray) -> np.ndarray | None:
    cv2, np = _cv2_np()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    h, w = sat.shape
    band = max(6, min(h, w) // 22)
    border_sat = np.concatenate(
        [sat[:band].ravel(), sat[-band:].ravel(), sat[:, :band].ravel(), sat[:, -band:].ravel()]
    )
    if float(np.median(border_sat)) > 42:
        return None
    thr = max(30, int(np.percentile(border_sat, 90)) + 14)
    mask = ((sat >= thr) & (val > 24)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = _largest_component(mask)
    if mask is None:
        return None
    return _fill_holes(mask)


def _grabcut_mask(bgr: np.ndarray, faces: list[dict] | None = None) -> np.ndarray | None:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    scale = min(1.0, 440 / float(max(h, w)))
    small = bgr if scale == 1.0 else cv2.resize(
        bgr, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    sh, sw = small.shape[:2]
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    if faces:
        mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
        band = max(3, min(sh, sw) // 30)
        mask[:band] = cv2.GC_BGD
        mask[-band:] = cv2.GC_BGD
        mask[:, :band] = cv2.GC_BGD
        mask[:, -band:] = cv2.GC_BGD
        for face in faces:
            x0, y0, x1, y1 = face["box"]
            sx0, sy0, sx1, sy1 = int(x0 * scale), int(y0 * scale), int(x1 * scale), int(y1 * scale)
            fw, fh = max(1, sx1 - sx0), max(1, sy1 - sy0)
            cv2.ellipse(
                mask,
                ((sx0 + sx1) // 2, (sy0 + sy1) // 2),
                (max(4, int(fw * 0.48)), max(4, int(fh * 0.55))),
                0, 0, 360, int(cv2.GC_FGD), -1,
            )
            cv2.rectangle(
                mask,
                (max(band + 1, sx0 - int(0.95 * fw)), min(sh - band - 2, sy1 - int(0.05 * fh))),
                (min(sw - band - 2, sx1 + int(0.95 * fw)), min(sh - band - 2, sy1 + int(2.8 * fh))),
                int(cv2.GC_PR_FGD),
                -1,
            )
        rect = (band + 1, band + 1, max(8, sw - 2 * band - 2), max(8, sh - 2 * band - 2))
        mode = cv2.GC_INIT_WITH_MASK
    else:
        mask = np.zeros((sh, sw), np.uint8)
        rect = (max(2, int(sw * 0.04)), max(2, int(sh * 0.03)), int(sw * 0.92), int(sh * 0.94))
        mode = cv2.GC_INIT_WITH_RECT
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 4, mode)
    except Exception:
        return None
    keep_s = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    keep_s = cv2.morphologyEx(
        keep_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2
    )
    keep_s = _largest_component(keep_s)
    if keep_s is None:
        return None
    keep = cv2.resize(_fill_holes(keep_s), (w, h), interpolation=cv2.INTER_NEAREST)
    return keep


def _crowded_scene(bgr: np.ndarray) -> bool:
    cv2, np = _cv2_np()
    dens = _edge_density(bgr)
    if dens >= 0.088:
        return True
    small = cv2.resize(bgr, (72, 72), interpolation=cv2.INTER_AREA)
    z = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, _ = cv2.kmeans(z, 8, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=8)
    major = int((counts > 0.06 * labels.size).sum())
    return dens >= 0.070 and major >= 6 and _border_std(bgr) > 40


def _pick_subject(bgr: np.ndarray, faces: list[dict]) -> np.ndarray | None:
    cv2, np = _cv2_np()
    if _crowded_scene(bgr):
        return None
    cands = [
        ("sat", _sat_mask(bgr)),
        ("chroma", _chroma_mask(bgr)),
        ("grab", _grabcut_mask(bgr, faces if faces else None)),
    ]
    ranked = sorted(((name, mask, _mask_score(mask)) for name, mask in cands), key=lambda t: t[2], reverse=True)
    _name, mask, quality = ranked[0]
    need = 0.28 if not faces else 0.34
    if mask is None or quality < need:
        # GrabCut animal masks can score modestly yet still be usable.
        grab = next((m for n, m, q in ranked if n == "grab" and m is not None), None)
        if grab is not None and 0.12 <= float(grab.mean()) <= 0.72 and _border_std(bgr) < 48:
            mask = grab
        else:
            return None
    if faces:
        face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        x0, y0, x1, y1 = face["box"]
        roi = mask[y0:y1, x0:x1]
        if roi.size == 0 or float(roi.mean()) < 0.42:
            return None
        if (x1 - x0) * (y1 - y0) > 0.30 * mask.size:
            return None
        ys, _xs = np.where(mask > 0)
        # Full-body shots need the legs; a torso-only mask is worse than keeping the scene.
        if ys.size and int(ys.max()) < 0.86 * mask.shape[0] and (y1 - y0) < 0.42 * mask.shape[0]:
            return None
    return _smooth_mask(mask, 3.4 if not faces else 2.8)


def _quantize_labels(bgr: np.ndarray, k: int, mask: np.ndarray | None = None) -> np.ndarray:
    cv2, np = _cv2_np()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    if mask is None:
        sample = lab.reshape(-1, 3).astype(np.float32)
    else:
        sample = lab[mask > 0].astype(np.float32)
        if sample.shape[0] < k * 8:
            sample = lab.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.7)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    flat = lab.reshape(-1, 3).astype(np.float32)
    dist = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(dist, axis=1).reshape(bgr.shape[:2]).astype(np.int32)
    if mask is not None:
        labels[mask == 0] = -1
    return labels


def _merge_small_labels(labels: np.ndarray, min_area: int) -> np.ndarray:
    cv2, np = _cv2_np()
    out = labels.copy()
    valid = out >= 0
    for _ in range(6):
        changed = False
        for lab in [int(v) for v in np.unique(out) if v >= 0]:
            mask = ((out == lab) & valid).astype(np.uint8)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area >= min_area:
                    continue
                comp = cc == i
                dil = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8))
                ring = (dil > 0) & (~comp) & valid
                neigh = out[ring]
                neigh = neigh[(neigh >= 0) & (neigh != lab)]
                if neigh.size == 0:
                    continue
                vals, counts = np.unique(neigh, return_counts=True)
                out[comp] = int(vals[int(np.argmax(counts))])
                changed = True
        if not changed:
            break
    return out


def _smooth_labels(labels: np.ndarray, ksize: int = 11) -> np.ndarray:
    cv2, np = _cv2_np()
    labs = [int(v) for v in np.unique(labels) if v >= 0]
    if not labs:
        return labels
    acc = []
    ksize = ksize if ksize % 2 else ksize + 1
    for lab in labs:
        channel = (labels == lab).astype(np.float32)
        acc.append(cv2.GaussianBlur(channel, (ksize, ksize), 0))
    stack = np.stack(acc, axis=0)
    idx = np.argmax(stack, axis=0)
    out = np.array(labs, np.int32)[idx]
    out[labels < 0] = -1
    return out


def _region_ink(labels: np.ndarray) -> np.ndarray:
    cv2, np = _cv2_np()
    ink = np.zeros(labels.shape, np.uint8)
    a, b = labels[:, 1:], labels[:, :-1]
    ink[:, 1:] |= ((a != b) & (a >= 0) & (b >= 0)).astype(np.uint8)
    a, b = labels[1:, :], labels[:-1, :]
    ink[1:, :] |= ((a != b) & (a >= 0) & (b >= 0)).astype(np.uint8)
    return ink


def _contour_ink(mask: np.ndarray, min_area: int = 40, smooth: float = 0.0016) -> np.ndarray:
    cv2, np = _cv2_np()
    ink = np.zeros(mask.shape, np.uint8)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        if abs(cv2.contourArea(cnt)) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, smooth * peri), True)
        cv2.polylines(ink, [approx], True, 1, 1, lineType=cv2.LINE_8)
    return ink


def _structural_ink(gray: np.ndarray, mask: np.ndarray | None, lo: int, hi: int) -> np.ndarray:
    cv2, np = _cv2_np()
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.15), lo, hi, L2gradient=True)
    ink = (edges > 0).astype(np.uint8)
    if mask is not None:
        ink[mask == 0] = 0
    return ink


def _face_interior_mask(shape: tuple[int, int], faces: list[dict]) -> np.ndarray:
    cv2, np = _cv2_np()
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        cx, cy = (x0 + x1) // 2, int(y0 + 0.54 * fh)
        cv2.ellipse(mask, (cx, cy), (max(8, int(0.58 * fw)), max(8, int(0.68 * fh))), 0, 0, 360, 1, -1)
    return mask


def _draw_face_features(ink: np.ndarray, bgr: np.ndarray, face: dict, detail: str) -> None:
    cv2, np = _cv2_np()
    x0, y0, x1, y1 = face["box"]
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    le, re, nose, lm, rm = face["lms"]
    eye_dist = float(np.linalg.norm(re - le))
    ang = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    for eye in (le, re):
        cx, cy = int(round(eye[0])), int(round(eye[1]))
        ew = max(8, int(0.195 * eye_dist))
        eh = max(5, int(0.105 * eye_dist + 0.012 * fh))
        cv2.ellipse(ink, (cx, cy), (ew, eh), ang, 0, 360, 1, 1, cv2.LINE_8)
        iris_r = max(2, int(0.48 * eh + 0.10 * ew))
        cv2.circle(ink, (cx, cy), iris_r, 1, 1, cv2.LINE_8)
        if detail != "simple":
            cv2.circle(ink, (cx, cy), max(1, iris_r // 2), 1, -1, cv2.LINE_8)
        by = cy - eh - max(4, fh // 24)
        cv2.ellipse(ink, (cx, by), (int(ew * 1.22), max(3, eh // 2 + 1)), ang, 205, 335, 1, 1, cv2.LINE_8)

    nx, ny = int(round(nose[0])), int(round(nose[1]))
    nw, nh = max(6, fw // 11), max(5, fh // 14)
    cv2.ellipse(ink, (nx, ny + nh // 3), (nw, nh), 0, 18, 162, 1, 1, cv2.LINE_8)
    if detail != "simple":
        cv2.ellipse(ink, (nx - nw // 2, ny + nh // 2), (max(2, nw // 3), max(2, nh // 3)), 0, 0, 360, 1, 1, cv2.LINE_8)
        cv2.ellipse(ink, (nx + nw // 2, ny + nh // 2), (max(2, nw // 3), max(2, nh // 3)), 0, 0, 360, 1, 1, cv2.LINE_8)

    mx = int((lm[0] + rm[0]) / 2)
    my = int((lm[1] + rm[1]) / 2)
    mw2 = max(8, int(0.54 * abs(rm[0] - lm[0])))
    mh2 = max(4, int(0.078 * fh))
    smile = my >= int(0.5 * (lm[1] + rm[1])) - 2
    cv2.ellipse(ink, (mx, my), (mw2, mh2), 0, 8, 172, 1, 1, cv2.LINE_8)
    cv2.ellipse(ink, (mx, my - mh2 // 3), (mw2, max(3, mh2 // 2)), 0, 198, 342, 1, 1, cv2.LINE_8)
    if detail != "simple" and smile:
        cv2.ellipse(ink, (mx, my + mh2 // 5), (max(6, mw2 - 4), max(2, mh2 // 2)), 0, 18, 162, 1, 1, cv2.LINE_8)


def _hair_and_beard(bgr: np.ndarray, faces: list[dict], detail: str) -> np.ndarray:
    cv2, np = _cv2_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.4)
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        xa, ya = max(0, x0 - int(0.48 * fw)), max(0, y0 - int(0.62 * fh))
        xb, yb = min(w, x1 + int(0.48 * fw)), min(h, y0 + int(0.42 * fh))
        roi = blur[ya:yb, xa:xb]
        if roi.size:
            thr = max(26, int(np.percentile(roi, 24)))
            dark = (roi <= thr).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=2)
            dark = _smooth_mask(dark, 2.4)
            # Ignore contours that merely retrace the ROI rectangle.
            dark[:2, :] = 0
            dark[-2:, :] = 0
            dark[:, :2] = 0
            dark[:, -2:] = 0
            local = _contour_ink(dark, min_area=max(50, int(0.012 * fw * fh)), smooth=0.0024)
            ink[ya:yb, xa:xb] = np.maximum(ink[ya:yb, xa:xb], local)
            if detail == "detailed":
                interior = ((cv2.Canny(roi, 50, 130) > 0) & (dark > 0)).astype(np.uint8)
                interior = _remove_small(interior, 28, min_span=22)
                ink[ya:yb, xa:xb] = np.maximum(ink[ya:yb, xa:xb], interior)
        # Beard / moustache as a colorable dark region, not texture.
        bx0, by0 = max(0, x0 + int(0.12 * fw)), max(0, y0 + int(0.52 * fh))
        bx1, by1 = min(w, x1 - int(0.12 * fw)), min(h, y1 + int(0.18 * fh))
        brow = blur[by0:by1, bx0:bx1]
        if brow.size:
            skin_med = float(np.median(blur[y0:y1, x0:x1])) if y1 > y0 and x1 > x0 else 120.0
            dark = (brow <= max(24, skin_med - 28)).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
            if 0.08 < float(dark.mean()) < 0.72:
                dark = _smooth_mask(dark, 2.2)
                dark[:2, :] = 0
                dark[-2:, :] = 0
                dark[:, :2] = 0
                dark[:, -2:] = 0
                local = _contour_ink(dark, min_area=max(40, int(0.01 * fw * fh)), smooth=0.003)
                ink[by0:by1, bx0:bx1] = np.maximum(ink[by0:by1, bx0:bx1], local)
    return ink


def _animal_features(bgr: np.ndarray, mask: np.ndarray, detail: str) -> np.ndarray:
    cv2, np = _cv2_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ink = np.zeros(gray.shape, np.uint8)
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return ink
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    head_cut = y0 + int(0.58 * (y1 - y0 + 1))
    blur = cv2.GaussianBlur(gray, (0, 0), 1.1)
    vals = blur[mask > 0]
    dark = ((blur <= max(18, int(np.percentile(vals, 12)))) & (mask > 0)).astype(np.uint8)
    # Cat eyes are often yellow-green rather than near-black.
    eye_color = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 45) & (hsv[:, :, 1] > 50) & (mask > 0)).astype(np.uint8)
    cand = np.maximum(dark, eye_color)
    cand[head_cut:] = 0
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, stats, cents = cv2.connectedComponentsWithStats(cand, 8)
    blobs = []
    h, w = gray.shape
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 18 or area > 0.025 * h * w:
            continue
        if max(ww, hh) / max(1, min(ww, hh)) > 2.6:
            continue
        blobs.append((area, int(cents[i][0]), int(cents[i][1]), ww, hh))
    blobs.sort(reverse=True)
    eyes = []
    for i, a in enumerate(blobs):
        for b in blobs[i + 1:]:
            if abs(a[2] - b[2]) > 0.10 * h:
                continue
            if abs(a[1] - b[1]) < 0.08 * w:
                continue
            ratio = max(a[0], b[0]) / max(1, min(a[0], b[0]))
            if ratio > 3.2:
                continue
            eyes = [a, b]
            break
        if eyes:
            break
    for _area, cx, cy, ww, hh in eyes:
        cv2.ellipse(ink, (cx, cy), (max(4, ww // 2 + 1), max(4, hh // 2 + 1)), 0, 0, 360, 1, 1, cv2.LINE_8)
        cv2.circle(ink, (cx, cy), max(2, min(ww, hh) // 4), 1, 1, cv2.LINE_8)
        if detail != "simple":
            # vertical slit for cats, round pupil otherwise
            if hh >= ww:
                cv2.ellipse(ink, (cx, cy), (max(1, ww // 6), max(2, hh // 3)), 0, 0, 360, 1, -1, cv2.LINE_8)
            else:
                cv2.circle(ink, (cx, cy), max(1, min(ww, hh) // 5), 1, -1, cv2.LINE_8)
    if eyes:
        ecx = int(np.mean([e[1] for e in eyes]))
        ecy = int(np.mean([e[2] for e in eyes]))
        nose_y = min(h - 2, ecy + max(10, int(0.10 * (y1 - y0))))
        # Nose: compact darker blob below the eyes.
        nose_roi = dark[max(0, nose_y - 18):min(h, nose_y + 22), max(0, ecx - 28):min(w, ecx + 28)]
        if nose_roi.size and nose_roi.sum() > 8:
            n2, cc2, st2, ct2 = cv2.connectedComponentsWithStats(nose_roi, 8)
            best = None
            for i in range(1, n2):
                area = int(st2[i, cv2.CC_STAT_AREA])
                if 8 <= area <= 400 and (best is None or area > best[0]):
                    best = (area, ct2[i], st2[i])
            if best:
                _, (px, py), st = best
                ncx = int(max(0, ecx - 28) + px)
                ncy = int(max(0, nose_y - 18) + py)
                cv2.ellipse(
                    ink, (ncx, ncy),
                    (max(4, int(st[cv2.CC_STAT_WIDTH]) // 2 + 1), max(3, int(st[cv2.CC_STAT_HEIGHT]) // 2 + 1)),
                    0, 0, 360, 1, 1, cv2.LINE_8,
                )
                cv2.ellipse(ink, (ncx, ncy + max(6, fh_span := max(8, (y1 - y0) // 18))), (max(8, (x1 - x0) // 16), max(4, fh_span // 2)), 0, 20, 160, 1, 1, cv2.LINE_8)
    # Ear interiors.
    head = mask.copy()
    head[head_cut:] = 0
    contours, _ = cv2.findContours(head * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is not None and len(hull) >= 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None:
                tips = []
                flat = defects.reshape(-1, 4)
                for i in range(flat.shape[0]):
                    _s, _e, f, depth = [int(v) for v in flat[i]]
                    if depth < 800:
                        continue
                    fx, fy = cnt[f][0]
                    if fy < y0 + 0.38 * (y1 - y0):
                        tips.append((int(fx), int(fy)))
                tips = sorted(tips, key=lambda p: p[0])[:2]
                for tx, ty in tips:
                    cv2.ellipse(ink, (int(tx), int(ty + 0.06 * (y1 - y0))), (max(8, (x1 - x0) // 18), max(10, (y1 - y0) // 14)), 0, 200, 340, 1, 1, cv2.LINE_8)
    return ink


def _object_interiors(bgr: np.ndarray, mask: np.ndarray, detail: str) -> np.ndarray:
    cv2, np = _cv2_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ink = np.zeros(gray.shape, np.uint8)
    vals = gray[mask > 0]
    if vals.size == 0:
        return ink
    dark = ((gray <= max(22, int(np.percentile(vals, 14)))) & (mask > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dark = _smooth_mask(dark, 2.0) if dark.sum() > 40 else dark
    ink = np.maximum(ink, _contour_ink(dark, min_area=max(36, int(0.0025 * mask.size)), smooth=0.003))
    # Stem: thin protrusion, often greener / darker than the body.
    stem = (((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 40)) & (mask > 0)).astype(np.uint8)
    if stem.sum() > 20:
        stem = _smooth_mask(stem, 1.6)
        ink = np.maximum(ink, _contour_ink(stem, min_area=18, smooth=0.004))
    if detail != "simple":
        # Specular highlights are not coloring regions. Keep only a large structural shade.
        hi = ((gray >= int(np.percentile(vals, 97))) & (mask > 0) & (hsv[:, :, 1] < 70)).astype(np.uint8)
        hi = cv2.morphologyEx(hi, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        if hi.sum() > 0.04 * mask.size:
            hi = _smooth_mask(hi, 3.0)
            ink = np.maximum(ink, _contour_ink(hi, min_area=max(120, int(0.012 * mask.size)), smooth=0.006))
        shadow = ((mask == 0) & (gray < np.percentile(gray, 18))).astype(np.uint8)
        shadow = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        if 80 < shadow.sum() < 0.10 * mask.size:
            ink = np.maximum(ink, _contour_ink(_smooth_mask(shadow, 2.6), min_area=80, smooth=0.004))
    return ink


def _looks_like_animal(bgr: np.ndarray, mask: np.ndarray) -> bool:
    cv2, np = _cv2_np()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1][mask > 0]
    # Bright fruit/objects are not animals even if a dark cavity looks round.
    if sat.size and float(np.median(sat)) > 90:
        return False
    feats = _animal_features(bgr, mask, "simple")
    return int(feats.sum()) >= 24


def _polish(ink: np.ndarray, line_w: int, close_k: int) -> np.ndarray:
    cv2, np = _cv2_np()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(2, close_k), max(2, close_k)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    h, w = ink.shape
    big = cv2.resize(ink * 255, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    rad = max(1, int(line_w))
    big = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1)))
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return (big > 0).astype(np.uint8)


def _to_print(ink_big: np.ndarray, src_shape: tuple[int, ...], print_side: int = PRINT_SIDE) -> np.ndarray:
    cv2, np = _cv2_np()
    h0, w0 = src_shape[:2]
    scale = print_side / float(max(h0, w0))
    tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    page = cv2.resize(ink_big * 255, (tw, th), interpolation=cv2.INTER_AREA)
    page = np.where(page > 96, 0, 255).astype(np.uint8)
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)


def photo_to_coloring(
    image_input: Any,
    detail: str = "normal",
    line_weight: int | None = None,
) -> dict:
    cv2, np = _cv2_np()
    detail = (detail or "normal").strip().lower()
    if detail not in DETAIL_PRESETS:
        detail = "normal"
    try:
        import coloring_lineart

        lined = coloring_lineart.coloring_from_lineart(
            image_input, detail=detail, line_weight=line_weight
        )
        if lined:
            return lined
    except Exception:
        pass
    cfg = DETAIL_PRESETS[detail]
    src = _as_bgr(image_input)
    bgr = _resize_max(src, cfg["work"])
    faces = detect_faces(bgr)
    flat = _flatten(bgr, cfg["flatten"] + (1 if detail == "simple" else 0))
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    crowded = _crowded_scene(bgr)
    subj = None if crowded else _pick_subject(bgr, faces)
    isolated = subj is not None
    min_area = max(40, int(cfg["min_frac"] * h * w))
    if crowded:
        min_area = int(min_area * 1.7)

    if faces and not crowded:
        import coloring_pages
        ink, person = coloring_pages.person_lineart(bgr, faces, detail)
        isolated = person is not None
        subj = person
    elif isolated and subj is not None:
        sil = _contour_ink(subj, min_area=int(0.008 * h * w), smooth=0.0012)
        ink = sil.copy()
        if faces:
            import coloring_pages
            face_ink, _person = coloring_pages.person_lineart(bgr, faces, detail)
            ink = np.maximum(ink, face_ink)
        else:
            if _looks_like_animal(bgr, subj):
                labels = _quantize_labels(flat, 4 if detail == "simple" else 5, subj)
                labels = _smooth_labels(_merge_small_labels(labels, int(min_area * 1.3)), 15)
                regions = _region_ink(labels)
                band = cv2.dilate(sil, np.ones((5, 5), np.uint8))
                regions[band > 0] = 0
                regions = _remove_small(regions, max(30, min_area), min_span=20)
                if detail != "simple":
                    ink = np.maximum(ink, regions)
                ink = np.maximum(ink, _animal_features(bgr, subj, detail))
            else:
                ink = np.maximum(ink, _object_interiors(flat, subj, detail))
        if not cfg["keep_bg"] and detail == "simple":
            pass
    else:
        if crowded:
            flat = _flatten(bgr, cfg["flatten"] + 2)
            gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        k = 3 if crowded else cfg["k"]
        labels = _quantize_labels(flat, k, None)
        labels = _smooth_labels(_merge_small_labels(labels, int(min_area * (4.2 if crowded else 1.0))), 41 if crowded else (21 if detail == "simple" else 13))
        ink = _region_ink(labels)
        struct = _structural_ink(gray, None, 78 + (28 if crowded else 0), 176 + (24 if crowded else 0))
        struct = _remove_small(struct, max(24, min_area // 2), min_span=40 if crowded else 18)
        if crowded:
            dens = cv2.boxFilter((struct > 0).astype(np.float32), -1, (25, 25))
            struct[dens > 0.10] = 0
            dens = cv2.boxFilter((ink > 0).astype(np.float32), -1, (25, 25))
            ink[dens > 0.12] = 0
        if detail != "simple" or crowded:
            ink = np.maximum(ink, struct)
        if crowded:
            ink = _remove_small(ink, max(80, int(min_area * 1.8)), min_span=44)
        if faces:
            import coloring_pages
            face_ink, _person = coloring_pages.person_lineart(bgr, faces, detail)
            face_m = _face_interior_mask((h, w), faces)
            ink[face_m > 0] = 0
            ink = np.maximum(ink, face_ink)
        if not cfg["keep_bg"]:
            dil = cv2.dilate(ink, np.ones((15, 15), np.uint8), iterations=2)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
            if n > 2:
                main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                main_mask = cv2.dilate((cc == main).astype(np.uint8), np.ones((25, 25), np.uint8))
                ink[main_mask == 0] = 0

    ink = _remove_small(ink, cfg["speckle"], min_span=14)
    weight = int(line_weight) if line_weight else cfg["line"]
    if faces:
        import coloring_pages
        face = coloring_pages.face_ink(bgr, faces)
        zone = coloring_pages.face_ellipse(ink.shape, faces, 0.14)
        body = ink.copy()
        feat = cv2.dilate(face, np.ones((3, 3), np.uint8))
        body[(feat > 0) & (zone > 0)] = 0
        polished = np.maximum(_polish(body, weight, cfg["close"]), _polish(face, 3, 1))
    else:
        polished = _polish(ink, weight, cfg["close"])
    page = _to_print(polished, bgr.shape)
    out = _encode_png(page)
    out.update({
        "engine": "photo-ops-coloring",
        "detail": detail,
        "faces": len(faces),
        "isolated": isolated,
        "answer": "Раскраска готова.",
    })
    return out



def _is_coloring_page(bgr: np.ndarray) -> bool:
    cv2, np = _cv2_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    white = float((gray >= 245).mean())
    black = float((gray <= 20).mean())
    mid = float(((gray > 20) & (gray < 245)).mean())
    return white > 0.55 and black > 0.01 and mid < 0.12


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size=size)


def _char_font(ch: str, size: int, bold: bool) -> ImageFont.FreeTypeFont:
    armenian = bool(_ARMENIAN_RE.search(ch))
    if armenian:
        name = "NotoSansArmenian-Bold.ttf" if bold else "NotoSansArmenian-Regular.ttf"
    else:
        name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
    path = FONT_DIR / name
    if not path.is_file():
        path = FONT_DIR / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")
    return _load_font(path, size)


def _text_width(text: str, size: int, bold: bool) -> int:
    width = 0
    dummy = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    for ch in text:
        font = _char_font(ch, size, bold)
        box = dummy.textbbox((0, 0), ch, font=font)
        width += max(1, box[2] - box[0])
    return width


def _wrap_text(text: str, size: int, bold: bool, max_width: int) -> list[str]:
    words = re.split(r"(\s+)", text.strip())
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = cur + word
        if cur and _text_width(trial, size, bold) > max_width:
            lines.append(cur.strip())
            cur = word.lstrip()
        else:
            cur = trial
    if cur.strip():
        lines.append(cur.strip())
    # Hard-wrap leftover long tokens.
    out: list[str] = []
    for line in lines or [text]:
        if _text_width(line, size, bold) <= max_width:
            out.append(line)
            continue
        buf = ""
        for ch in line:
            if buf and _text_width(buf + ch, size, bold) > max_width:
                out.append(buf)
                buf = ch
            else:
                buf += ch
        if buf:
            out.append(buf)
    return out or [text]


def _draw_mixed_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    bold: bool,
    fill,
    stroke_fill,
    stroke_width: int,
) -> None:
    x, y = xy
    dummy = draw
    for ch in text:
        font = _char_font(ch, size, bold)
        dummy.text(
            (x, y), ch, font=font, fill=fill,
            stroke_width=stroke_width, stroke_fill=stroke_fill,
        )
        box = dummy.textbbox((x, y), ch, font=font, stroke_width=stroke_width)
        x += max(1, box[2] - box[0] - stroke_width)


def write_text_on_image(
    image_input: Any,
    text: str,
    position: str = "bottom",
    font_size: int | None = None,
    style: str | None = None,
) -> dict:
    cv2, np = _cv2_np()
    text = (text or "").strip()
    if not text:
        raise ValueError("нужен текст для надписи")
    bgr = _as_bgr(image_input)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    w, h = img.size
    coloring = (style or "").lower() in ("coloring", "hollow", "outline") or (
        style is None and _is_coloring_page(bgr)
    )
    bold = True
    margin = max(16, int(0.04 * min(w, h)))
    max_width = w - 2 * margin
    size = int(font_size) if font_size else max(28, int(min(w, h) * 0.075))
    lines = _wrap_text(text, size, bold, max_width)
    while size > 18 and (
        len(lines) > 5 or any(_text_width(ln, size, bold) > max_width for ln in lines)
        or len(lines) * int(size * 1.28) > int(h * 0.38)
    ):
        size -= 2
        lines = _wrap_text(text, size, bold, max_width)
    line_h = int(size * 1.28)
    block_h = line_h * len(lines)
    pos = (position or "bottom").strip().lower()
    if pos in ("top", "сверху", "վերև"):
        y0 = margin
    elif pos in ("center", "centre", "центр", "կենտրոն"):
        y0 = max(margin, (h - block_h) // 2)
    else:
        y0 = max(margin, h - margin - block_h)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if coloring:
        fill = (255, 255, 255, 0)
        stroke_fill = (0, 0, 0, 255)
        stroke = max(2, size // 14)
    else:
        # Contrast against the band under the text.
        band = np.array(img.crop((0, y0, w, min(h, y0 + block_h + 4))))
        lum = float(band.mean()) if band.size else 128.0
        if lum < 140:
            fill = (255, 255, 255, 255)
            stroke_fill = (0, 0, 0, 255)
        else:
            fill = (20, 20, 20, 255)
            stroke_fill = (255, 255, 255, 255)
        stroke = max(2, size // 16)

    for i, line in enumerate(lines):
        tw = _text_width(line, size, bold)
        x = max(margin, (w - tw) // 2)
        y = y0 + i * line_h
        _draw_mixed_text(draw, (x, y), line, size, bold, fill, stroke_fill, stroke)

    base = img.convert("RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    out_bgr = cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)
    out = _encode_png(out_bgr)
    out.update({
        "engine": "photo-ops-text",
        "text": text,
        "position": pos,
        "style": "coloring" if coloring else "photo",
        "answer": "Надпись добавлена.",
    })
    return out


def _face_protect_mask(bgr: np.ndarray, faces: list[dict]) -> np.ndarray:
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        cx = (x0 + x1) // 2
        # Cover cheeks, eyes, nose and mouth. Leave the crown free so a hat can sit on the head.
        cy = int(y0 + 0.56 * fh)
        cv2.ellipse(
            mask,
            (cx, cy),
            (max(8, int(0.56 * fw)), max(8, int(0.58 * fh))),
            0, 0, 360, 1.0, -1,
        )
    if mask.max() <= 0:
        return mask
    k = max(31, int(0.07 * min(h, w)) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    # Keep the inner face fully original; only the rim is feathered.
    hard = (mask >= 0.55).astype(np.float32)
    hard = cv2.GaussianBlur(hard, (k, k), 0)
    return np.clip(np.maximum(mask, hard), 0.0, 1.0)


def add_object_to_photo(
    image_input: Any,
    instruction: str,
    seed: int | None = None,
    account_id: str | None = None,
    photo_model_id: str | None = None,
    edited_bgr: np.ndarray | None = None,
) -> dict:
    cv2, np = _cv2_np()
    src = _as_bgr(image_input)
    faces = detect_faces(src)
    if edited_bgr is None:
        from media import edit_image
        ok, buf = cv2.imencode(".png", src)
        if not ok:
            raise RuntimeError("png encode failed")
        data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        edited = edit_image(
            data_url, instruction, seed=seed,
            account_id=account_id, photo_model_id=photo_model_id,
        )
        edited_bgr = _as_bgr(edited.get("image_b64") or "")
        engine = edited.get("engine") or "sd-node-7860-edit"
        enhanced = edited.get("enhanced")
    else:
        engine = "photo-ops-composite"
        enhanced = instruction
    if edited_bgr.shape[:2] != src.shape[:2]:
        edited_bgr = cv2.resize(edited_bgr, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_CUBIC)
    if faces:
        mask = _face_protect_mask(src, faces)[:, :, None]
        composed = (
            src.astype(np.float32) * mask + edited_bgr.astype(np.float32) * (1.0 - mask)
        )
        out_bgr = np.clip(composed, 0, 255).astype(np.uint8)
    else:
        out_bgr = edited_bgr
    out = _encode_png(out_bgr)
    out.update({
        "engine": engine,
        "enhanced": enhanced,
        "faces_protected": len(faces),
        "prompt": instruction,
        "answer": "Объект добавлен, лицо сохранено.",
    })
    return out


def _extract_quoted(text: str) -> str | None:
    m = _QUOTED.search(text or "")
    if m:
        return m.group(1).strip()
    return None


def _extract_write_text(text: str) -> str:
    quoted = _extract_quoted(text)
    if quoted:
        return quoted
    t = text or ""
    t = re.sub(
        r"(?i)(напиши|написать|надпись|подпиши|napishi|napisat|գրիր|գրել|write|caption)\s*",
        " ",
        t,
    )
    t = re.sub(
        r"(?i)\b(на\s+(нём|нем|фото|картинке|этом)|on\s+(it|the\s+photo|this)|վրան)\b",
        " ",
        t,
    )
    t = re.sub(r"(?i)\b(сверху|снизу|в\s*центре|top|bottom|center)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" :,-")
    return t


def _extract_add_instruction(text: str) -> str:
    quoted = _extract_quoted(text)
    if quoted:
        return "add " + quoted
    return (text or "").strip()


def detect_edit_intent(text: str, has_image: bool = False) -> dict | None:
    t = (text or "").strip()
    if not t:
        return None
    if re.search(r"(опиши|что\s+(на|изображ)|describe|what('s| is)\s+(on|in))", t, re.I):
        return None
    coloring = bool(_COLORING_RE.search(t))
    writing = bool(_TEXT_RE.search(t))
    adding = bool(_ADD_RE.search(t))
    if not (coloring or writing or adding):
        return None
    if not has_image and not coloring and not writing and not adding:
        return None
    detail = "normal"
    if _DETAIL_SIMPLE.search(t):
        detail = "simple"
    elif _DETAIL_DETAILED.search(t):
        detail = "detailed"
    position = "bottom"
    if _POS_TOP.search(t):
        position = "top"
    elif _POS_CENTER.search(t):
        position = "center"
    elif _POS_BOTTOM.search(t):
        position = "bottom"
    # Prefer the most specific request when several verbs appear.
    if coloring and not writing:
        return {"op": "photo_to_coloring", "detail": detail, "instruction": t}
    if writing:
        payload = _extract_write_text(t)
        return {
            "op": "write_text_on_image",
            "text": payload,
            "position": position,
            "then_coloring": coloring,
            "detail": detail,
            "instruction": t,
        }
    if adding:
        return {"op": "add_object_to_photo", "instruction": _extract_add_instruction(t)}
    if coloring:
        return {"op": "photo_to_coloring", "detail": detail, "instruction": t}
    return None


def apply_photo_op(
    image_input: Any,
    intent_or_instruction: Any,
    *,
    seed: int | None = None,
    account_id: str | None = None,
    photo_model_id: str | None = None,
) -> dict:
    if isinstance(intent_or_instruction, dict):
        intent = intent_or_instruction
    else:
        intent = detect_edit_intent(str(intent_or_instruction or ""), has_image=True) or {
            "op": "edit",
            "instruction": str(intent_or_instruction or ""),
        }
    op = intent.get("op")
    if op == "photo_to_coloring":
        return _public_result(photo_to_coloring(image_input, detail=intent.get("detail") or "normal"))
    if op == "write_text_on_image":
        text = intent.get("text") or _extract_write_text(intent.get("instruction") or "")
        result = write_text_on_image(
            image_input, text, position=intent.get("position") or "bottom"
        )
        if intent.get("then_coloring"):
            colored = photo_to_coloring(result["bytes"], detail=intent.get("detail") or "normal")
            # Re-draw hollow text so letters stay colorable after outlining.
            return _public_result(write_text_on_image(
                colored["bytes"], text,
                position=intent.get("position") or "bottom",
                style="coloring",
            ))
        return _public_result(result)
    if op == "add_object_to_photo":
        return _public_result(add_object_to_photo(
            image_input,
            intent.get("instruction") or "",
            seed=seed,
            account_id=account_id,
            photo_model_id=photo_model_id,
        ))
    from media import edit_image
    if isinstance(image_input, str):
        image_url = image_input
    else:
        cv2, np = _cv2_np()
        bgr = _as_bgr(image_input)
        ok, buf = cv2.imencode(".png", bgr)
        image_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return _public_result(edit_image(
        image_url,
        intent.get("instruction") or str(intent_or_instruction or ""),
        seed=seed,
        account_id=account_id,
        photo_model_id=photo_model_id,
    ))


def _public_result(result: dict) -> dict:
    out = dict(result or {})
    out.pop("bytes", None)
    return out


def latest_chat_image(messages: list[dict] | None, session_id: str | None = None, user_id: str | None = None) -> str | None:
    for msg in reversed(messages or []):
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = ((part.get("image_url") or {}) if isinstance(part.get("image_url"), dict) else {}).get("url")
                    if url:
                        return url
        elif isinstance(content, str) and content.startswith("data:image"):
            return content
        extra = msg.get("extra") or {}
        if extra.get("image_b64"):
            mime = extra.get("mime") or "image/png"
            raw = extra["image_b64"]
            if isinstance(raw, str) and raw.startswith("data:"):
                return raw
            return f"data:{mime};base64,{raw}"
        media_id = str(extra.get("media_id") or "").strip()
        if media_id and user_id:
            try:
                import media_store
                row = media_store.get_owned(user_id, media_id)
                if row and Path(row["path"]).is_file():
                    data = Path(row["path"]).read_bytes()
                    mime = row.get("mime") or "image/png"
                    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
            except Exception:
                pass
    if session_id and user_id:
        try:
            import chat_persist as cp
            import media_store
            for msg in reversed(cp.load_messages(session_id)):
                extra = msg.get("extra") or {}
                media_id = str(extra.get("media_id") or "").strip()
                if media_id:
                    row = media_store.get_owned(user_id, media_id)
                    if row and Path(row["path"]).is_file():
                        data = Path(row["path"]).read_bytes()
                        mime = row.get("mime") or "image/png"
                        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
                if extra.get("image_b64"):
                    mime = extra.get("mime") or "image/png"
                    raw = extra["image_b64"]
                    if isinstance(raw, str) and str(raw).startswith("data:"):
                        return raw
                    return f"data:{mime};base64,{raw}"
            rows = media_store.list_owned(user_id, limit=20)
            for row in rows:
                if session_id and row.get("session_id") and row.get("session_id") != session_id:
                    continue
                owned = media_store.get_owned(user_id, row["id"])
                if owned and Path(owned["path"]).is_file():
                    data = Path(owned["path"]).read_bytes()
                    mime = owned.get("mime") or "image/png"
                    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        except Exception:
            pass
    return None
