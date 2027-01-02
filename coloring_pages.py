"""Photo-to-coloring line art that keeps real facial contours.

CPU only. Uses the YuNet landmarks already bundled with photo_ops.
Faces are traced from the photograph: eyelids, brows, nose and lips stay
where they are in the picture. Clothing texture is flattened so plaid and
pores do not become noise.
"""
from __future__ import annotations

import photo_ops

CV2_MISSING_RU = "для раскрасок установите opencv-python-headless"


def _cv2_np():
    """Load OpenCV/numpy only inside photo-ops that need them."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(CV2_MISSING_RU) from exc
    return cv2, np


def face_trace_smooth(ys, k=6):
    cv2, np = _cv2_np()
    src = np.asarray(ys, np.float32)
    out = src.copy()
    span = max(1, int(k))
    for i in range(len(src)):
        out[i] = float(np.median(src[max(0, i - span): min(len(src), i + span + 1)]))
    src = out.copy()
    for i in range(len(src)):
        out[i] = float(np.mean(src[max(0, i - span): min(len(src), i + span + 1)]))
    return np.round(out).astype(np.int32)


def guided_filter(guide, src, radius, eps):
    cv2, np = _cv2_np()
    r = max(1, int(radius))
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, k)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, k)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k)


def remove_small(ink, min_area, min_span=0):
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if area >= min_area and span >= min_span:
            out[cc == i] = 1
    return out


def drop_compact(ink, max_area, max_span):
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = ink.copy()
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if area <= max_area and span <= max_span:
            out[cc == i] = 0
    return out


def skeleton(ink):
    cv2, np = _cv2_np()
    img = (ink > 0).astype(np.uint8)
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    guard = 0
    while guard < 40:
        eroded = cv2.erode(img, element)
        opened = cv2.dilate(eroded, element)
        skel = np.maximum(skel, cv2.subtract(img, opened))
        img = eroded
        guard += 1
        if cv2.countNonZero(img) == 0:
            break
    return skel


def xdog(gray, sigma, k, tau, eps, phi, cut=0.32):
    cv2, np = _cv2_np()
    g = gray.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
    dog = g1 - tau * g2
    soft = np.where(dog >= eps, 1.0, 1.0 + np.tanh(phi * (dog - eps)))
    return (soft < cut).astype(np.uint8)


def face_ellipse(shape, faces, grow=0.06):
    cv2, np = _cv2_np()
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        cv2.ellipse(
            m,
            ((x0 + x1) // 2, int(y0 + 0.52 * fh)),
            (max(8, int((0.50 + grow) * fw)), max(8, int((0.60 + grow) * fh))),
            0, 0, 360, 1, -1,
        )
    return m


def eye_band(shape, faces):
    cv2, np = _cv2_np()
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            cv2.ellipse(
                m,
                (cx, cy - int(0.04 * eye_dist)),
                (max(10, int(0.50 * eye_dist)), max(8, int(0.32 * eye_dist))),
                0, 0, 360, 1, -1,
            )
    return m


def prep_gray(bgr, face=False):
    # Face path stays closer to the photo so nose, lids and lips survive.
    cv2, np = _cv2_np()
    x = cv2.bilateralFilter(bgr, 9, 26 if face else 56, 26 if face else 56)
    try:
        x = cv2.edgePreservingFilter(x, flags=1, sigma_s=22 if face else 54, sigma_r=0.16 if face else 0.38)
    except Exception:
        pass
    x = cv2.bilateralFilter(x, 7, 18 if face else 36, 18 if face else 36)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    if face:
        gray = cv2.createCLAHE(clipLimit=1.28, tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    gray = np.clip(guided_filter(g, g, 4 if face else 10, 0.006 if face else 0.016) * 255.0, 0, 255).astype(np.uint8)
    return x, gray


def smooth_face(bgr):
    cv2, np = _cv2_np()
    x = cv2.bilateralFilter(bgr, 11, 32, 32)
    try:
        x = cv2.edgePreservingFilter(x, flags=1, sigma_s=26, sigma_r=0.18)
    except Exception:
        pass
    x = cv2.bilateralFilter(x, 9, 18, 18)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.18, tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    gray = np.clip(guided_filter(g, g, 5, 0.006) * 255.0, 0, 255).astype(np.uint8)
    return x, gray


def skin_mask(bgr, faces):
    cv2, np = _cv2_np()
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    h, w = bgr.shape[:2]
    samples = []
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        roi = ycrcb[max(0, y0 + int(0.28 * fh)): min(h, y0 + int(0.62 * fh)),
                    max(0, x0 + int(0.22 * fw)): min(w, x1 - int(0.22 * fw))]
        if roi.size:
            samples.append(roi.reshape(-1, 3))
    if not samples:
        return np.zeros((h, w), np.uint8)
    med = np.median(np.concatenate(samples, axis=0), axis=0)
    dist = np.abs(ycrcb[:, :, 1].astype(np.int16) - int(med[1])) + np.abs(ycrcb[:, :, 2].astype(np.int16) - int(med[2]))
    # Tight chroma, then keep only skin that is connected to a photographed face.
    # Warm plaid, bokeh and wood otherwise flood the shirt and background.
    mask = (dist <= 22).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    seed = face_ellipse((h, w), faces, 0.02)
    n, cc, _, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept = np.zeros_like(mask)
    for i in range(1, n):
        if np.any((cc == i) & (seed > 0)):
            kept[cc == i] = 1
    return kept


def draw_smooth_outline(ink, mask, min_area, thickness=2, holes=False):
    """Draw a closed, photo-smoothed contour. No polygon approximation."""
    cv2, np = _cv2_np()
    if mask is None or not np.any(mask):
        return
    sm = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 3.4)
    clean = (sm >= 0.46).astype(np.uint8)
    mode = cv2.RETR_CCOMP if holes else cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(clean * 255, mode, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        if abs(cv2.contourArea(cnt)) < min_area:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 8:
            cv2.drawContours(ink, [cnt], -1, 1, thickness, lineType=cv2.LINE_AA)
            continue
        span = max(3, min(17, len(pts) // 22))
        sm_pts = pts.copy()
        for i in range(len(pts)):
            idx = [(i + k) % len(pts) for k in range(-span, span + 1)]
            sm_pts[i] = pts[idx].mean(axis=0)
        cv2.polylines(ink, [np.round(sm_pts).astype(np.int32)], True, 1, thickness, lineType=cv2.LINE_AA)


def grabcut_with_torso(bgr, faces):
    cv2, np = _cv2_np()
    cv2.setRNGSeed(0)
    h, w = bgr.shape[:2]
    scale = min(1.0, 480 / float(max(h, w)))
    small = bgr if scale == 1.0 else cv2.resize(bgr, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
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
        cv2.ellipse(mask, ((sx0 + sx1) // 2, (sy0 + sy1) // 2), (max(4, int(fw * 0.48)), max(4, int(fh * 0.55))), 0, 0, 360, int(cv2.GC_FGD), -1)
        cv2.rectangle(
            mask,
            (max(band + 1, sx0 - int(1.20 * fw)), min(sh - band - 2, sy1 - int(0.04 * fh))),
            (min(sw - band - 2, sx1 + int(1.20 * fw)), sh - band - 2),
            int(cv2.GC_PR_FGD),
            -1,
        )
        for px, py in (
            (sx0 - int(0.28 * fw), min(sh - band - 3, sy1 + int(0.30 * fh))),
            (sx1 + int(0.28 * fw), min(sh - band - 3, sy1 + int(0.30 * fh))),
            ((sx0 + sx1) // 2, min(sh - band - 3, sy1 + int(0.20 * fh))),
            (sx0 + int(0.10 * fw), min(sh - band - 3, sy1 + int(0.55 * fh))),
            (sx1 - int(0.10 * fw), min(sh - band - 3, sy1 + int(0.55 * fh))),
            (sx0 - int(0.55 * fw), min(sh - band - 3, sy1 + int(0.90 * fh))),
            (sx1 + int(0.55 * fw), min(sh - band - 3, sy1 + int(0.90 * fh))),
        ):
            if band < px < sw - band and band < py < sh - band:
                cv2.circle(mask, (int(px), int(py)), max(3, fw // 12), int(cv2.GC_FGD), -1)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (band + 1, band + 1, max(8, sw - 2 * band - 2), max(8, sh - 2 * band - 2))
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return None
    keep_s = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    keep_s = cv2.morphologyEx(keep_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    keep = cv2.resize(photo_ops._fill_holes(keep_s), (w, h), interpolation=cv2.INTER_NEAREST)
    return photo_ops._largest_component(keep)


def _smooth_poly(pts, k=4):
    cv2, np = _cv2_np()
    if len(pts) < 3:
        return np.array(pts, np.int32)
    arr = np.array(pts, np.float32)
    sm = arr.copy()
    for i in range(len(arr)):
        sl = arr[max(0, i - k): min(len(arr), i + k + 1)]
        sm[i, 1] = float(np.median(sl[:, 1]))
    return sm.astype(np.int32)


def _draw_curve(ink, pts, x0, y0, k=4):
    cv2, np = _cv2_np()
    if len(pts) < 6:
        return
    poly = _smooth_poly(pts, k)
    poly[:, 0] += x0
    poly[:, 1] += y0
    cv2.polylines(ink, [poly], False, 1, 1, lineType=cv2.LINE_8)


def _iris_ink(bgr, faces):
    """Trace the photographed iris as a closed contour, not a stamp."""
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    ink = np.zeros((h, w), np.uint8)
    gray = cv2.cvtColor(cv2.bilateralFilter(bgr, 7, 18, 18), cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            rw = max(8, int(0.22 * eye_dist))
            rh = max(6, int(0.16 * eye_dist))
            x0, x1 = max(0, cx - rw), min(w, cx + rw)
            y0, y1 = max(0, cy - rh), min(h, cy + rh)
            roi = blur[y0:y1, x0:x1]
            if roi.size < 16:
                continue
            thr = int(np.percentile(roi, 28))
            dark = (roi <= max(16, thr)).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            n, cc, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
            best = None
            lx, ly = cx - x0, cy - y0
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                if area < 6 or area > 0.62 * roi.size:
                    continue
                if max(ww, hh) / max(1, min(ww, hh)) > 2.2:
                    continue
                dist = ((float(cents[i][0]) - lx) ** 2 + (float(cents[i][1]) - ly) ** 2) ** 0.5
                if dist > 0.22 * eye_dist:
                    continue
                score = area - 6.0 * dist
                if best is None or score > best[0]:
                    best = (score, i)
            if best is None:
                continue
            blob = (cc == best[1]).astype(np.uint8)
            contours, _ = cv2.findContours(blob * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea) + np.array([[[x0, y0]]])
            if len(cnt) >= 5:
                (ex, ey), (aw, ah), ang = cv2.fitEllipse(cnt)
                if 3 <= max(aw, ah) <= 0.40 * eye_dist:
                    cv2.ellipse(
                        ink,
                        (int(round(ex)), int(round(ey))),
                        (max(2, int(round(aw / 2))), max(2, int(round(ah / 2)))),
                        ang, 0, 360, 1, 1, cv2.LINE_8,
                    )
            else:
                cv2.drawContours(ink, [cnt], -1, 1, 1)
    return ink


def _drop_roi_borders(ink, band):
    """Drop mouth edges that merely retrace the search ellipse."""
    cv2, np = _cv2_np()
    if ink is None or not ink.any():
        return ink
    border = cv2.morphologyEx(band, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    border = cv2.dilate(border, np.ones((3, 3), np.uint8))
    out = ink.copy()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((out > 0).astype(np.uint8), 8)
    for i in range(1, n):
        comp = cc == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        if np.count_nonzero(comp & (border > 0)) > 0.55 * area:
            out[comp] = 0
    return out


def _outline_blobs(mask):
    cv2, np = _cv2_np()
    out = np.zeros_like(mask)
    n, cc, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = (cc == i).astype(np.uint8)
        fill = area / float(max(1, ww * hh))
        if fill > 0.38 and area > 28:
            contours, _ = cv2.findContours(comp * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, contours, -1, 1, 1)
        else:
            out[comp > 0] = 1
    return out


def _drop_lash_ticks(eye, faces):
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((eye > 0).astype(np.uint8), 8)
    out = np.zeros_like(eye)
    min_span = 12
    for face in faces:
        eye_dist = float(np.linalg.norm(face["lms"][1] - face["lms"][0]))
        min_span = max(min_span, int(0.12 * eye_dist))
    for i in range(1, n):
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if hh > ww * 1.25 and max(ww, hh) < min_span:
            continue
        if max(ww, hh) < 7:
            continue
        out[cc == i] = 1
    return out


def _lid_envelopes(eye_ink, faces):
    """Turn photographed eye edges into smooth upper and lower lid curves."""
    cv2, np = _cv2_np()
    h, w = eye_ink.shape
    ink = np.zeros((h, w), np.uint8)
    closed = cv2.morphologyEx(eye_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3)))
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            rw = max(10, int(0.46 * eye_dist))
            rh = max(7, int(0.24 * eye_dist))
            x0, x1 = max(0, cx - rw), min(w, cx + rw)
            y0, y1 = max(0, cy - rh), min(h, cy + rh)
            roi = closed[y0:y1, x0:x1]
            upper, lower = [], []
            max_span = max(6, int(0.30 * eye_dist))
            mid = cy - y0
            for xv in range(roi.shape[1]):
                ys = np.where(roi[:, xv] > 0)[0]
                if ys.size < 1:
                    continue
                near = ys[np.abs(ys - mid) <= max_span]
                if near.size == 0:
                    continue
                upper.append([xv, int(near.min())])
                if int(near.max()) > int(near.min()):
                    lower.append([xv, int(near.max())])
            if len(upper) >= 7:
                _draw_curve(ink, upper, x0, y0, 5)
            if len(lower) >= 7:
                _draw_curve(ink, lower, x0, y0, 5)
            if len(upper) >= 7 and len(lower) >= 7:
                cv2.line(ink, (x0 + upper[0][0], y0 + upper[0][1]), (x0 + lower[0][0], y0 + lower[0][1]), 1, 1)
                cv2.line(ink, (x0 + upper[-1][0], y0 + upper[-1][1]), (x0 + lower[-1][0], y0 + lower[-1][1]), 1, 1)
            elif len(upper) < 7:
                ink[y0:y1, x0:x1] = np.maximum(ink[y0:y1, x0:x1], roi)
    return ink


def lid_ink(bgr, gray, faces):
    """Photo eyelids from smoothed edges, cleaned into printable lid curves."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    edges = xdog(gray, 0.78, 1.6, 0.982, -0.010, 16.0, 0.30)
    canny = (cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 0.85), 22, 64) > 0).astype(np.uint8)
    edges = np.maximum(edges, canny)
    eyes = eye_band((h, w), faces)
    eye = edges.copy()
    eye[eyes == 0] = 0
    eye = cv2.morphologyEx(eye, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    eye = _outline_blobs(eye)
    eye = _drop_lash_ticks(eye, faces)
    ink = _lid_envelopes(eye, faces)
    ink = np.maximum(ink, _iris_ink(bgr, faces))
    return ink


def brow_ink(bgr, faces):
    """Trace each photographed brow as a smoothed closed ridge."""
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    ink = np.zeros((h, w), np.uint8)
    gray = cv2.cvtColor(cv2.bilateralFilter(bgr, 7, 24, 24), cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.3)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            y0, y1 = max(0, cy - int(0.40 * eye_dist)), max(1, cy - int(0.08 * eye_dist))
            x0, x1 = max(0, cx - int(0.46 * eye_dist)), min(w, cx + int(0.46 * eye_dist))
            roi = blur[y0:y1, x0:x1]
            if roi.size < 24:
                continue
            thr = int(np.percentile(roi, 42))
            dark = (roi <= max(22, thr)).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 3)), iterations=1)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 2)))
            n, cc, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
            best = None
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                if area < 18 or ww < 0.28 * eye_dist or hh > 0.28 * eye_dist:
                    continue
                if best is None or area > best[0]:
                    best = (area, i)
            if best is None:
                continue
            blob = (cc == best[1]).astype(np.uint8)
            upper, lower = [], []
            for xv in np.where(blob.any(axis=0))[0]:
                ys = np.where(blob[:, xv] > 0)[0]
                if ys.size:
                    upper.append([int(xv), int(ys.min())])
                    lower.append([int(xv), int(ys.max())])
            _draw_curve(ink, upper, x0, y0, 5)
            if len(lower) >= 6:
                _draw_curve(ink, lower, x0, y0, 5)
            if len(upper) >= 6 and len(lower) >= 6:
                cv2.line(ink, (x0 + upper[0][0], y0 + upper[0][1]), (x0 + lower[0][0], y0 + lower[0][1]), 1, 1)
                cv2.line(ink, (x0 + upper[-1][0], y0 + upper[-1][1]), (x0 + lower[-1][0], y0 + lower[-1][1]), 1, 1)
    return ink


def nose_ink(gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.15)
    fine = (cv2.Canny(blur, 16, 48) > 0).astype(np.uint8)
    xdog_e = xdog(gray, 0.70, 1.6, 0.980, -0.012, 18.0, 0.28)
    edges = np.maximum(fine, xdog_e)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        nx, ny = face["lms"][2]
        fh = max(8, face["box"][3] - face["box"][1])
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            band,
            (int(nx), int(ny) + int(0.02 * fh)),
            (max(8, int(0.28 * eye_dist)), max(8, int(0.20 * fh))),
            0, 0, 360, 1, -1,
        )
        local = edges.copy()
        local[band == 0] = 0
        local = _drop_roi_borders(local, band)
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        local = remove_small(local, 8, 8)
        ink = np.maximum(ink, local)
        y0, y1 = max(0, int(ny) - int(0.02 * fh)), min(h, int(ny) + int(0.12 * fh))
        x0, x1 = max(0, int(nx) - int(0.24 * eye_dist)), min(w, int(nx) + int(0.24 * eye_dist))
        roi = blur[y0:y1, x0:x1]
        if roi.size < 16:
            continue
        dark = (roi <= int(np.percentile(roi, 24))).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(dark * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = abs(cv2.contourArea(cnt))
            if area < 5 or area > 0.05 * eye_dist * eye_dist:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0.28 * eye_dist or bh > 0.12 * fh:
                continue
            cnt = cnt + np.array([[[x0, y0]]])
            cv2.drawContours(ink, [cnt], -1, 1, 1)
    return ink


def lip_contour(bgr, gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    lab = cv2.cvtColor(cv2.bilateralFilter(bgr, 7, 24, 24), cv2.COLOR_BGR2LAB)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        lm, rm = face["lms"][3], face["lms"][4]
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        my = int((float(lm[1]) + float(rm[1])) / 2)
        mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(band, (mx, my), (int(0.58 * mw), max(7, int(0.13 * fh))), 0, 0, 360, 1, -1)
        inner = np.zeros((h, w), np.uint8)
        cv2.ellipse(inner, (mx, my), (int(0.50 * mw), max(5, int(0.10 * fh))), 0, 0, 360, 1, -1)
        a = lab[:, :, 1]
        avals = a[band > 0]
        gvals = gray[band > 0]
        if avals.size < 20:
            continue
        lips = (((a >= int(np.percentile(avals, 62))) | (gray <= int(np.percentile(gvals, 34)))) & (inner > 0)).astype(np.uint8)
        lips = cv2.morphologyEx(lips, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)), iterations=2)
        lips = cv2.morphologyEx(lips, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(lips * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        area = abs(cv2.contourArea(cnt))
        x, y, bw, bh = cv2.boundingRect(cnt)
        if area < 0.012 * fw * fh or bw < 0.28 * mw or bh > 0.22 * fh or bw / max(1, bh) < 1.35:
            continue
        if area > 0.72 * float(np.count_nonzero(inner)):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, 0.004 * peri), True)
        cv2.polylines(ink, [approx], True, 1, 1, lineType=cv2.LINE_8)
        teeth = ((gray >= int(np.percentile(gvals, 78))) & (lips > 0)).astype(np.uint8)
        if teeth.sum() > 10:
            tcontours, _ = cv2.findContours(teeth * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for tc in tcontours:
                if abs(cv2.contourArea(tc)) < 0.004 * fw * fh:
                    continue
                tperi = cv2.arcLength(tc, True)
                cv2.polylines(ink, [cv2.approxPolyDP(tc, max(1.0, 0.01 * tperi), True)], True, 1, 1, lineType=cv2.LINE_8)
    return ink


def mouth_ink(bgr, gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = lip_contour(bgr, gray, faces)
    fine = (cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 0.8), 16, 50) > 0).astype(np.uint8)
    xdog_e = xdog(gray, 0.68, 1.6, 0.978, -0.012, 18.0, 0.28)
    edges = np.maximum(fine, xdog_e)
    mouths = np.zeros((h, w), np.uint8)
    for face in faces:
        lm, rm = face["lms"][3], face["lms"][4]
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        my = int((float(lm[1]) + float(rm[1])) / 2)
        mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
        fh = max(8, face["box"][3] - face["box"][1])
        cv2.ellipse(mouths, (mx, my), (int(0.62 * mw), max(8, int(0.14 * fh))), 0, 0, 360, 1, -1)
    local = edges.copy()
    local[mouths == 0] = 0
    local = _drop_roi_borders(local, mouths)
    local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    local = remove_small(local, 8, 8)
    if int(ink.sum()) < 12:
        ink = np.maximum(ink, local)
    else:
        # Keep the photographed mouth opening even when the lip contour is present.
        ink = np.maximum(ink, local)
    return ink


def face_planes(gray, faces):
    """Soft facial planes after pores are gone: cheek hollows and nose shadow."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    edges = xdog(gray, 0.92, 1.6, 0.986, -0.007, 14.0, 0.34)
    canny = (cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.15), 34, 90) > 0).astype(np.uint8)
    edges = np.maximum(edges, canny)
    fm = face_ellipse((h, w), faces, 0.04)
    edges[fm == 0] = 0
    eyes = eye_band((h, w), faces)
    brows = np.zeros((h, w), np.uint8)
    mouths = np.zeros((h, w), np.uint8)
    noses = np.zeros((h, w), np.uint8)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            cv2.ellipse(brows, (cx, cy - int(0.22 * eye_dist)), (max(10, int(0.50 * eye_dist)), max(6, int(0.16 * eye_dist))), 0, 0, 360, 1, -1)
        nx, ny = face["lms"][2]
        fh = max(8, face["box"][3] - face["box"][1])
        cv2.ellipse(noses, (int(nx), int(ny) + int(0.04 * fh)), (max(8, int(0.26 * eye_dist)), max(8, int(0.18 * fh))), 0, 0, 360, 1, -1)
        lm, rm = face["lms"][3], face["lms"][4]
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        my = int((float(lm[1]) + float(rm[1])) / 2)
        mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
        cv2.ellipse(mouths, (mx, my), (int(0.68 * mw), max(8, int(0.15 * fh))), 0, 0, 360, 1, -1)
    keep = np.maximum(np.maximum(eyes, brows), np.maximum(noses, mouths))
    dens = cv2.boxFilter(edges.astype(np.float32), -1, (9, 9))
    edges[(dens > 0.18) & (keep == 0)] = 0
    edges[eyes > 0] = 0
    edges[brows > 0] = 0
    edges[noses > 0] = 0
    edges[mouths > 0] = 0
    edges = drop_compact(edges, 12, 6)
    edges = remove_small(edges, 12, 10)
    return edges


def feature_masks(shape, faces):
    """Eyes, brows, nose and mouth boxes. These get a finer edge threshold."""
    cv2, np = _cv2_np()
    h, w = shape
    eyes = eye_band((h, w), faces)
    brows = np.zeros((h, w), np.uint8)
    noses = np.zeros((h, w), np.uint8)
    mouths = np.zeros((h, w), np.uint8)
    zone = face_ellipse((h, w), faces, 0.10)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        fh = max(8, face["box"][3] - face["box"][1])
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            cv2.ellipse(
                brows,
                (cx, cy - int(0.20 * eye_dist)),
                (max(10, int(0.52 * eye_dist)), max(6, int(0.18 * eye_dist))),
                0, 0, 360, 1, -1,
            )
        nx, ny = face["lms"][2]
        cv2.ellipse(
            noses,
            (int(nx), int(ny) + int(0.02 * fh)),
            (max(8, int(0.30 * eye_dist)), max(8, int(0.20 * fh))),
            0, 0, 360, 1, -1,
        )
        lm, rm = face["lms"][3], face["lms"][4]
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        my = int((float(lm[1]) + float(rm[1])) / 2)
        mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
        cv2.ellipse(mouths, (mx, my), (int(0.72 * mw), max(8, int(0.18 * fh))), 0, 0, 360, 1, -1)
    return eyes, brows, noses, mouths, zone


def outline_thick(ink, max_radius=2.6):
    """Turn filled blobs into outlines. Compact pupils stay filled."""
    cv2, np = _cv2_np()
    src = (ink > 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(src, 8)
    out = np.zeros_like(src)
    for i in range(1, n):
        comp = (cc == i).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
        area = int(stats[i, cv2.CC_STAT_AREA])
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if float(dist.max()) > max_radius and not (area <= 90 and span <= 16):
            edge = cv2.morphologyEx(comp, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            out[edge > 0] = 1
        else:
            out[comp > 0] = 1
    return out


def face_gray(bgr):
    """Edge-preserving face gray. Pores and highlights drop; lids and lips stay."""
    cv2, np = _cv2_np()
    x = cv2.bilateralFilter(bgr, 11, 40, 40)
    try:
        x = cv2.edgePreservingFilter(x, flags=1, sigma_s=28, sigma_r=0.22)
    except Exception:
        pass
    x = cv2.bilateralFilter(x, 9, 22, 22)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.22, tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    return np.clip(guided_filter(g, g, 4, 0.0035) * 255, 0, 255).astype(np.uint8)


def keep_long(ink, min_span):
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    for i in range(1, n):
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if span >= min_span:
            out[cc == i] = 1
    return out


def smooth_lines(ink, sigma=0.8):
    cv2, np = _cv2_np()
    if ink is None or not ink.any():
        return ink
    thick = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    blur = cv2.GaussianBlur(thick.astype(np.float32), (0, 0), sigma)
    return skeleton((blur >= 0.38).astype(np.uint8))


def drop_short_ticks(ink, faces, min_frac=0.08):
    cv2, np = _cv2_np()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    min_span = 8
    for face in faces:
        eye_dist = float(np.linalg.norm(face["lms"][1] - face["lms"][0]))
        min_span = max(min_span, int(min_frac * eye_dist))
    for i in range(1, n):
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if max(ww, hh) < min_span and min(ww, hh) <= 4:
            continue
        out[cc == i] = 1
    return out


def face_edges(bgr, faces):
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    gray = face_gray(bgr)
    fw = 80
    dark = False
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw = max(fw, int(x1 - x0))
        roi = gray[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if roi.size and float(np.median(roi)) < 108:
            dark = True
    if dark:
        gray = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.bilateralFilter(gray, 7, 18, 18)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.05 if dark else (0.72 if fw > 280 else 0.9))
    if dark:
        base = (cv2.Canny(blur, 22, 62) > 0).astype(np.uint8)
        fine = (cv2.Canny(blur, 12, 38) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 9, 28) > 0).astype(np.uint8)
    elif fw >= 400:
        base = (cv2.Canny(blur, 26, 74) > 0).astype(np.uint8)
        fine = (cv2.Canny(blur, 14, 42) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 8, 26) > 0).astype(np.uint8)
    else:
        base = (cv2.Canny(blur, 18, 54) > 0).astype(np.uint8)
        fine = (cv2.Canny(blur, 11, 34) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 7, 22) > 0).astype(np.uint8)
    return gray, blur, base, fine, soft, fw, dark


def pupil_ink(gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    blur = cv2.GaussianBlur(gray, (0, 0), 0.9)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        for eye in (le, re):
            cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
            rw, rh = max(5, int(0.18 * eye_dist)), max(4, int(0.14 * eye_dist))
            x0, x1 = max(0, cx - rw), min(w, cx + rw + 1)
            y0, y1 = max(0, cy - rh), min(h, cy + rh + 1)
            roi = blur[y0:y1, x0:x1]
            if roi.size < 9:
                continue
            thr = min(int(np.percentile(roi, 24)), int(np.median(roi) - 6))
            dark = (roi <= max(8, thr)).astype(np.uint8)
            n, cc, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
            best = None
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                if area < 3 or ww > 0.24 * eye_dist or hh > 0.22 * eye_dist:
                    continue
                dist = ((float(cents[i][0]) - (cx - x0)) ** 2 + (float(cents[i][1]) - (cy - y0)) ** 2) ** 0.5
                if dist > 0.14 * eye_dist:
                    continue
                score = area - 4 * dist
                if best is None or score > best[0]:
                    best = (score, cents[i], ww, hh)
            if best is None:
                continue
            px = int(round(x0 + best[1][0]))
            py = int(round(y0 + best[1][1]))
            pr = int(np.clip(round(0.16 * (best[2] + best[3])), 1, max(2, int(0.05 * eye_dist))))
            cv2.circle(ink, (px, py), pr, 1, 1)
            if pr >= 2:
                cv2.circle(ink, (px, py), max(1, pr - 1), 1, -1)
    return ink


def region_photo_edges(soft, band, min_span):
    cv2, np = _cv2_np()
    local = soft.copy()
    local[band == 0] = 0
    local = _drop_roi_borders(local, band)
    local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    local = keep_long(local, min_span)
    if not local.any():
        return local
    return smooth_lines(skeleton(local), 0.7)


def nose_ink(blur, soft, faces):
    cv2, np = _cv2_np()
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    for face in faces:
        le, re = face["lms"][0], face["lms"][1]
        eye_dist = float(np.linalg.norm(re - le))
        nx, ny = [int(round(float(v))) for v in face["lms"][2]]
        fh = max(8, face["box"][3] - face["box"][1])
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            band,
            (nx, ny + int(0.01 * fh)),
            (max(10, int(0.36 * eye_dist)), max(12, int(0.22 * fh))),
            0, 0, 360, 1, -1,
        )
        local = region_photo_edges(soft, band, max(10, int(0.09 * eye_dist)))
        # Drop short vertical ticks that are not the nose bridge.
        n, cc, stats, _ = cv2.connectedComponentsWithStats((local > 0).astype(np.uint8), 8)
        cleaned = np.zeros_like(local)
        for i in range(1, n):
            ww = int(stats[i, cv2.CC_STAT_WIDTH])
            hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if hh > 1.8 * ww and hh < 0.16 * fh:
                continue
            cleaned[cc == i] = 1
        ink = np.maximum(ink, cleaned)
        y0, y1 = max(0, ny - int(0.02 * fh)), min(h, ny + int(0.12 * fh))
        x0, x1 = max(0, nx - int(0.26 * eye_dist)), min(w, nx + int(0.26 * eye_dist))
        roi = blur[y0:y1, x0:x1]
        if roi.size < 16:
            continue
        dark = (roi <= int(np.percentile(roi, 18))).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(dark * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = abs(cv2.contourArea(cnt))
            if area < 4 or area > 0.04 * eye_dist * eye_dist:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0.24 * eye_dist or bh > 0.11 * fh:
                continue
            cnt = cnt + np.array([[[x0, y0]]])
            cv2.drawContours(ink, [cnt], -1, 1, 1)
    return ink


def mouth_ink(blur, soft, faces):
    cv2, np = _cv2_np()
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    for face in faces:
        lm, rm = face["lms"][3], face["lms"][4]
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        my = int((float(lm[1]) + float(rm[1])) / 2)
        mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
        fh = max(8, face["box"][3] - face["box"][1])
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(band, (mx, my + int(0.02 * fh)), (int(0.74 * mw), max(10, int(0.22 * fh))), 0, 0, 360, 1, -1)
        ink = np.maximum(ink, region_photo_edges(soft, band, max(8, int(0.10 * mw))))
        # Trace the photographed mouth opening so the lower lip is not dropped.
        y0, y1 = max(0, my - int(0.08 * fh)), min(h, my + int(0.12 * fh))
        x0, x1 = max(0, mx - int(0.58 * mw)), min(w, mx + int(0.58 * mw))
        roi = blur[y0:y1, x0:x1]
        if roi.size >= 20:
            gap = (roi <= int(np.percentile(roi, 22))).astype(np.uint8)
            gap = cv2.morphologyEx(gap, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 3)))
            contours, _ = cv2.findContours(gap * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                _x, _y, bw, bh = cv2.boundingRect(cnt)
                if bw >= 0.35 * mw and bh <= 0.16 * fh and bw / max(1, bh) >= 1.6:
                    cnt = cnt + np.array([[[x0, y0]]])
                    cv2.drawContours(ink, [cnt], -1, 1, 1)
        # If the soft edges missed a lip, trace the darker lip band from the photo.
        if int(ink[band > 0].sum()) < max(12, int(0.20 * mw)):
            y0, y1 = max(0, my - int(0.12 * fh)), min(h, my + int(0.14 * fh))
            x0, x1 = max(0, mx - int(0.62 * mw)), min(w, mx + int(0.62 * mw))
            roi = blur[y0:y1, x0:x1]
            if roi.size < 20:
                continue
            lips = (roi <= int(np.percentile(roi, 34))).astype(np.uint8)
            lips = cv2.morphologyEx(lips, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)))
            lips = cv2.morphologyEx(lips, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            contours, _ = cv2.findContours(lips * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = abs(cv2.contourArea(cnt))
            _x, _y, bw, bh = cv2.boundingRect(cnt)
            if area < 0.06 * roi.size or bw < 0.40 * mw or bh > 0.24 * fh:
                continue
            cnt = cnt + np.array([[[x0, y0]]])
            cv2.drawContours(ink, [cnt], -1, 1, 1)
    return ink


def face_ink(bgr, faces):
    """Photo contours of eyes, brows, nose and lips. No stamped features."""
    import face_trace
    return face_trace.face_ink(bgr, faces)


def photo_hairline(bgr, gray, face):
    """Walk up from the forehead to the photographed hair edge."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    le, re = face["lms"][0], face["lms"][1]
    eye_y = int(min(float(le[1]), float(re[1])))
    eye_dist = float(np.linalg.norm(re - le))
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    x0, y0, x1, y1 = face["box"]
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    fy0 = max(0, eye_y - int(0.30 * eye_dist))
    fy1 = max(fy0 + 2, eye_y - int(0.12 * eye_dist))
    fx0 = max(0, int(min(float(le[0]), float(re[0])) + 0.10 * eye_dist))
    fx1 = min(w, int(max(float(le[0]), float(re[0])) - 0.10 * eye_dist))
    fore = blur[fy0:fy1, fx0:fx1]
    if fore.size < 12:
        return []
    ref = float(np.median(fore))
    # Shaved scalps match the forehead. A crown highlight is not a hairline.
    crown_y0 = max(0, min(y0, eye_y - int(0.78 * eye_dist)))
    crown_y1 = max(crown_y0 + 2, eye_y - int(0.46 * eye_dist))
    crown = blur[crown_y0:crown_y1, fx0:fx1]
    if crown.size and float(np.percentile(crown, 28)) >= ref - 12.0:
        return []
    cheek = ycrcb[max(0, y0 + int(0.40 * fh)): min(h, y0 + int(0.58 * fh)),
                  max(0, x0 + int(0.30 * fw)): min(w, x1 - int(0.30 * fw))]
    if cheek.size:
        cheek_med = np.median(cheek.reshape(-1, 3), axis=0)
    else:
        cheek_med = np.array([ref, 150, 110], np.float32)
    x_left = max(0, int(min(float(le[0]), float(re[0])) - 0.22 * eye_dist))
    x_right = min(w - 1, int(max(float(le[0]), float(re[0])) + 0.22 * eye_dist))
    y_start = min(h - 1, max(1, eye_y - int(0.14 * eye_dist)))
    y_stop = max(0, eye_y - int(0.70 * eye_dist))
    pts = []
    for x in range(x_left, x_right + 1):
        hairline = None
        skin_run = 0
        for y in range(y_start, y_stop, -1):
            val = float(blur[y, x])
            chroma = abs(int(ycrcb[y, x, 1]) - int(cheek_med[1])) + abs(int(ycrcb[y, x, 2]) - int(cheek_med[2]))
            is_hair = val <= ref - 16.0 or (chroma >= 18 and val <= ref - 6.0)
            is_skin = (val >= ref - 10.0 and chroma <= 16) or val >= ref - 3.0
            if is_skin and not is_hair:
                skin_run += 1
                continue
            if is_hair and skin_run >= 3:
                hairline = y
                break
        if hairline is not None:
            pts.append([x, hairline])
    if len(pts) < max(8, int(0.45 * (x_right - x_left + 1))):
        return []
    arr = np.array(pts, np.int32)
    arr[:, 1] = face_trace_smooth(arr[:, 1], 14)
    med = float(np.median(arr[:, 1]))
    # A hairline that sits on the brows or the crown is a failed trace.
    if med > eye_y - 0.18 * eye_dist or med < eye_y - 0.62 * eye_dist:
        return []
    if float(np.std(arr[:, 1])) > 0.16 * eye_dist:
        return []
    if int(arr[:, 1].max()) - int(arr[:, 1].min()) > int(0.36 * eye_dist):
        return []
    return arr.tolist()


def hair_mask(bgr, gray, faces, person=None):
    """Photo hair mass grown from the crown, including ponytails and curls."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    hair = np.zeros((h, w), np.uint8)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.2)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = skin_mask(bgr, faces)
    for face in faces:
        x0, y0, x1, y1 = [int(v) for v in face["box"]]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        le, re = face["lms"][0], face["lms"][1]
        eye_y = int(min(float(le[1]), float(re[1])))
        eye_dist = float(np.linalg.norm(re - le))
        fy0 = max(0, eye_y - int(0.30 * eye_dist))
        fy1 = max(fy0 + 2, eye_y - int(0.12 * eye_dist))
        fx0 = max(0, int(min(float(le[0]), float(re[0])) + 0.10 * eye_dist))
        fx1 = min(w, int(max(float(le[0]), float(re[0])) - 0.10 * eye_dist))
        fore = blur[fy0:fy1, fx0:fx1]
        if fore.size < 12:
            fore = blur[max(0, y0 + int(0.16 * fh)): min(h, y0 + int(0.30 * fh)),
                        max(0, x0 + int(0.28 * fw)): min(w, x1 - int(0.28 * fw))]
        ref = float(np.median(fore)) if fore.size else 120.0
        cheek = ycrcb[max(0, y0 + int(0.40 * fh)): min(h, y0 + int(0.58 * fh)),
                      max(0, x0 + int(0.30 * fw)): min(w, x1 - int(0.30 * fw))]
        if cheek.size:
            cheek_med = np.median(cheek.reshape(-1, 3), axis=0)
            chroma = (
                np.abs(ycrcb[:, :, 1].astype(np.int16) - int(cheek_med[1]))
                + np.abs(ycrcb[:, :, 2].astype(np.int16) - int(cheek_med[2]))
            )
        else:
            chroma = np.zeros((h, w), np.int16)
        # Crown band sits above the forehead. Highlighted hair can be lighter
        # than a shadowed forehead, so darkness is measured on the darker hairs.
        cx0 = max(0, x0 - int(0.08 * fw))
        cx1 = min(w, x1 + int(0.08 * fw))
        cy0 = max(0, min(y0, eye_y - int(0.92 * eye_dist)) - int(0.08 * fh))
        cy1 = max(cy0 + 2, eye_y - int(0.34 * eye_dist))
        crown_probe = blur[cy0:cy1, cx0:cx1]
        if crown_probe.size == 0:
            continue
        if person is not None:
            pm = person[cy0:cy1, cx0:cx1]
            vals = crown_probe[pm > 0] if np.any(pm) else crown_probe.reshape(-1)
        else:
            vals = crown_probe.reshape(-1)
        if vals.size < 12:
            continue
        crown_dark = float(np.percentile(vals, 22))
        dark_ratio = float((vals <= min(ref - 14.0, crown_dark + 28.0)).mean())
        side_dark = blur[max(0, eye_y - int(0.20 * eye_dist)): min(h, eye_y + int(0.35 * eye_dist)),
                         max(0, x0 - int(0.18 * fw)): min(w, x0 + int(0.08 * fw))]
        side_ratio = float((side_dark <= ref - 22.0).mean()) if side_dark.size else 0.0
        # Shaved scalps match the forehead. Do not invent a hair cap.
        if dark_ratio < 0.10 and side_ratio < 0.08 and crown_dark >= ref - 10.0:
            continue
        zone = np.zeros((h, w), np.uint8)
        head_bot = min(h, max(y1, eye_y + int(0.55 * fh)))
        zone[0:head_bot, max(0, x0 - int(0.55 * fw)): min(w, x1 + int(0.55 * fw))] = 1
        hang0 = min(h - 1, max(0, eye_y + int(0.28 * eye_dist)))
        hang1 = min(h, max(y1 + int(0.35 * fh), eye_y + int(2.10 * eye_dist)))
        zone[hang0:hang1, max(0, x0 - int(0.95 * fw)): min(w, x0 + int(0.26 * fw))] = 1
        zone[hang0:hang1, max(0, x1 - int(0.26 * fw)): min(w, x1 + int(0.95 * fw))] = 1
        inner = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            inner,
            ((x0 + x1) // 2, int(min(h - 1, eye_y + 0.42 * eye_dist))),
            (max(6, int(0.36 * fw)), max(6, int(0.52 * eye_dist))),
            0, 0, 360, 1, -1,
        )
        # Dark cloth is not hair. Saturated shirts stay out even when they are dark.
        cloth = (hsv[:, :, 1] >= 62) & (np.arange(h)[:, None] >= min(h - 1, y1 - int(0.02 * fh)))
        grow_thr = min(ref - 10.0, max(crown_dark + 42.0, 48.0))
        if ref < 90:
            # Shadowed foreheads sit close to dark hair. Use the darker crown hairs.
            grow_thr = min(grow_thr, max(36.0, crown_dark + 36.0))
        brown = (chroma >= 15) & (blur <= ref - 6.0) & (inner == 0) & (blur <= grow_thr + 16.0)
        dark = blur <= grow_thr
        allow = (zone > 0) & (dark | brown) & (~cloth) & ((skin == 0) | (blur <= ref - 34.0) | brown)
        allow[(inner > 0) & (blur > ref - 18.0)] = False
        brow_band = np.zeros((h, w), np.uint8)
        brow_band[max(0, eye_y - int(0.18 * eye_dist)): min(h, eye_y + int(0.14 * eye_dist)),
                  max(0, x0 + int(0.04 * fw)): min(w, x1 - int(0.04 * fw))] = 1
        allow[brow_band > 0] = False
        crown = np.zeros((h, w), np.uint8)
        crown[0: min(h, max(2, eye_y - int(0.18 * eye_dist))), max(0, x0 - int(0.42 * fw)): min(w, x1 + int(0.42 * fw))] = 1
        seed = allow & (crown > 0) & ((blur <= min(grow_thr, crown_dark + 22.0)) | brown)
        if int(seed.sum()) < 16:
            seed = allow & (crown > 0)
        grown = seed.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        allow_u8 = allow.astype(np.uint8)
        for _ in range(26):
            nxt = cv2.dilate(grown, kernel)
            nxt[allow_u8 == 0] = 0
            if int(nxt.sum()) == int(grown.sum()):
                break
            grown = nxt
        # Ponytails and side curls hang beside the neck and must touch the head.
        side = np.zeros((h, w), np.uint8)
        side[hang0:hang1, max(0, x0 - int(0.95 * fw)): min(w, x0 + int(0.30 * fw))] = 1
        side[hang0:hang1, max(0, x1 - int(0.30 * fw)): min(w, x1 + int(0.95 * fw))] = 1
        side_allow = ((side > 0) & (blur <= min(ref - 18.0, grow_thr + 8.0)) & (~cloth) & (skin == 0)).astype(np.uint8)
        side_grown = (side_allow & (cv2.dilate(grown, np.ones((21, 21), np.uint8)) > 0)).astype(np.uint8)
        for _ in range(14):
            nxt = cv2.dilate(side_grown, kernel)
            nxt[side_allow == 0] = 0
            if int(nxt.sum()) == int(side_grown.sum()):
                break
            side_grown = nxt
        grown = np.maximum(grown, side_grown)
        if person is not None:
            grown = grown & cv2.dilate(person, np.ones((17, 17), np.uint8))
        close_k = 25 if eye_dist > 140 else (17 if eye_dist > 80 else 11)
        grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)), iterations=1)
        grown = cv2.morphologyEx(grown, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # Fill only small crown highlights. Do not paint a bar across the forehead.
        filled = photo_ops._fill_holes(grown)
        gap = (filled > 0) & (grown == 0)
        if np.any(gap):
            n_gap, cc_gap, stats_gap, _ = cv2.connectedComponentsWithStats(gap.astype(np.uint8), 8)
            for i in range(1, n_gap):
                area = int(stats_gap[i, cv2.CC_STAT_AREA])
                top = int(stats_gap[i, cv2.CC_STAT_TOP])
                if area <= max(70, int(0.012 * fw * fh)) and top < eye_y - int(0.18 * eye_dist):
                    grown[cc_gap == i] = 1
        # Hairline: lowest hair above the brows, then clear forehead skin under it.
        x_left = max(0, int(min(float(le[0]), float(re[0])) - 0.34 * eye_dist))
        x_right = min(w - 1, int(max(float(le[0]), float(re[0])) + 0.34 * eye_dist))
        y_top = max(0, min(y0, eye_y - int(0.78 * eye_dist)))
        y_bot = max(y_top + 2, eye_y - int(0.06 * eye_dist))
        line = []
        for x in range(x_left, x_right + 1):
            col = grown[y_top:y_bot, x]
            ys = np.where(col > 0)[0]
            if ys.size:
                line.append([x, y_top + int(ys.max())])
        if len(line) >= max(8, int(0.40 * (x_right - x_left + 1))):
            arr = np.array(line, np.int32)
            arr[:, 1] = face_trace_smooth(arr[:, 1], 12)
            med = float(np.median(arr[:, 1]))
            if eye_y - 0.64 * eye_dist <= med <= eye_y - 0.16 * eye_dist:
                for x, y in arr:
                    grown[min(h, int(y) + 1): min(h, eye_y + int(0.06 * eye_dist)), int(x)] = 0
        traced = photo_hairline(bgr, gray, face)
        if traced:
            for x, y in traced:
                grown[min(h, int(y) + 2): min(h, eye_y + int(0.05 * eye_dist)), int(x)] = 0
        # Forehead, eyes and mouth stay out of the hair mass.
        face_clear = np.zeros((h, w), np.uint8)
        face_clear[max(0, eye_y - int(0.08 * eye_dist)): min(h, y1 + int(0.04 * fh)),
                   max(0, x0 + int(0.06 * fw)): min(w, x1 - int(0.06 * fw))] = 1
        grown[(face_clear > 0) & ((skin > 0) | (blur >= ref - 12.0))] = 0
        mouth_y = int((float(face["lms"][3][1]) + float(face["lms"][4][1])) / 2)
        grown[min(h, mouth_y):, max(0, x0 + int(0.08 * fw)): min(w, x1 - int(0.08 * fw))] = 0
        sm = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 2.4)
        grown = (sm >= 0.45).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(grown, 8)
        kept = np.zeros_like(grown)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < max(28, int(0.0035 * fw * fh)):
                continue
            if np.any((cc == i) & (crown > 0)):
                kept[cc == i] = 1
        hair = np.maximum(hair, kept)
    return hair


def hair_ink(bgr, gray, faces, person):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    hair = hair_mask(bgr, gray, faces, person)
    if not np.any(hair):
        return ink
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        le, re = face["lms"][0], face["lms"][1]
        eye_y = int(min(float(le[1]), float(re[1])))
        eye_dist = float(np.linalg.norm(re - le))
        local = hair.copy()
        # Outer hair silhouette plus the photographed hairline. Hole contours
        # turn gaps in the mask into jagged inner-face edges.
        draw_smooth_outline(ink, local, max(40, int(0.008 * fw * fh)), 2, holes=False)
        hairline = []
        x_left = max(0, int(min(float(le[0]), float(re[0])) - 0.32 * eye_dist))
        x_right = min(w - 1, int(max(float(le[0]), float(re[0])) + 0.32 * eye_dist))
        y_top = max(0, min(y0, eye_y - int(0.74 * eye_dist)))
        y_bot = max(y_top + 2, eye_y - int(0.08 * eye_dist))
        for x in range(x_left, x_right + 1):
            col = hair[y_top:y_bot, x]
            ys = np.where(col > 0)[0]
            if ys.size:
                hairline.append([x, y_top + int(ys.max())])
        drew_line = False
        if len(hairline) >= max(8, int(0.42 * (x_right - x_left + 1))):
            pts = np.array(hairline, np.int32)
            pts[:, 1] = face_trace_smooth(pts[:, 1], 12)
            med = float(np.median(pts[:, 1]))
            span = int(pts[:, 1].max()) - int(pts[:, 1].min())
            if eye_y - 0.66 * eye_dist <= med <= eye_y - 0.14 * eye_dist and span <= int(0.42 * eye_dist):
                cv2.polylines(ink, [pts], False, 1, 2, lineType=cv2.LINE_AA)
                drew_line = True
        if not drew_line:
            traced = photo_hairline(bgr, gray, face)
            if traced:
                pts = np.array(traced, np.int32)
                cv2.polylines(ink, [pts], False, 1, 2, lineType=cv2.LINE_AA)
        # Drop stray hair ink that landed on open facial skin below the brows.
        skin = skin_mask(bgr, faces)
        inner = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            inner,
            ((x0 + x1) // 2, int(min(h - 1, eye_y + 0.55 * eye_dist))),
            (max(6, int(0.34 * fw)), max(6, int(0.70 * eye_dist))),
            0, 0, 360, 1, -1,
        )
        inner[: max(0, eye_y + int(0.08 * eye_dist))] = 0
        ink[(inner > 0) & (skin > 0) & (hair == 0)] = 0
    return ink


def beard_ink(gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.8)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        lm, rm = face["lms"][3], face["lms"][4]
        my = int((float(lm[1]) + float(rm[1])) / 2)
        cheek = blur[max(0, y0 + int(0.38 * fh)): min(h, y0 + int(0.52 * fh)), max(0, x0 + int(0.20 * fw)): min(w, x1 - int(0.20 * fw))]
        chin = blur[min(h - 1, my): min(h, y1 + int(0.08 * fh)), max(0, x0 + int(0.18 * fw)): min(w, x1 - int(0.18 * fw))]
        if cheek.size == 0 or chin.size == 0:
            continue
        chin_delta = float(np.median(cheek) - np.median(chin))
        chin_tex = float(np.median(cv2.absdiff(chin, cv2.GaussianBlur(chin, (0, 0), 1.6)))) if chin.size else 0.0
        # Dark skin and chin shadow are not a beard. Real facial hair is both
        # darker than the cheek and locally textured.
        if chin_delta < 24 or (chin_delta < 34 and chin_tex < 3.4):
            continue
        zone = np.zeros((h, w), np.uint8)
        mx = int((float(lm[0]) + float(rm[0])) / 2)
        cv2.ellipse(
            zone,
            (mx, min(h - 1, my + int(0.10 * fh))),
            (max(8, int(0.40 * fw)), max(8, int(0.30 * fh))),
            0, 0, 360, 1, -1,
        )
        thr = min(float(np.median(cheek)) - 26.0, float(np.median(chin)) + 8.0)
        dark = ((blur <= thr) & (zone > 0)).astype(np.uint8)
        cv2.ellipse(dark, (mx, my), (max(8, int(0.36 * abs(float(rm[0] - lm[0])))), max(5, int(0.08 * fh))), 0, 0, 360, 0, -1)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        sm = cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 2.4)
        dark = (sm >= 0.44).astype(np.uint8)
        zone_ys, zone_xs = np.where(zone > 0)
        zw = int(zone_xs.max() - zone_xs.min() + 1) if zone_xs.size else 1
        zh = int(zone_ys.max() - zone_ys.min() + 1) if zone_ys.size else 1
        # One cleaned beard mass, not every chin-shadow blob.
        n_b, cc_b, stats_b, _ = cv2.connectedComponentsWithStats(dark, 8)
        best_b = None
        for i in range(1, n_b):
            area = int(stats_b[i, cv2.CC_STAT_AREA])
            if area < max(40, int(0.012 * fw * fh)):
                continue
            if best_b is None or area > best_b[0]:
                best_b = (area, i)
        if best_b is not None:
            beard = (cc_b == best_b[1]).astype(np.uint8)
            x, y, bw, bh = cv2.boundingRect(beard)
            fill = float(best_b[0]) / float(max(1, bw * bh))
            boxed = (bw > 0.86 * zw and bh > 0.78 * zh) and fill > 0.78
            if not boxed and not (chin_delta < 28 and bw > 0.80 * zw and bh > 0.64 * zh):
                if not (y > my + int(0.22 * fh) and bh < 0.18 * fh):
                    beard = cv2.morphologyEx(beard, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
                    sm_b = cv2.GaussianBlur(beard.astype(np.float32), (0, 0), 2.8)
                    beard = (sm_b >= 0.42).astype(np.uint8)
                    draw_smooth_outline(ink, beard, max(40, int(0.012 * fw * fh)), 2)
        mx0 = max(0, mx - int(0.28 * fw))
        mx1 = min(w, mx + int(0.28 * fw))
        my0 = max(0, my - int(0.12 * fh))
        my1 = min(h, my - int(0.01 * fh))
        roi = blur[my0:my1, mx0:mx1]
        if roi.size > 20:
            dark_m = (roi <= float(np.median(cheek)) - 18).astype(np.uint8)
            dark_m = cv2.morphologyEx(dark_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 3)))
            contours, _ = cv2.findContours(dark_m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                if abs(cv2.contourArea(cnt)) < 12:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                # A filled mustache search window becomes a rectangle.
                if bw >= dark_m.shape[1] - 3 or bh >= dark_m.shape[0] - 3:
                    continue
                if bw > 0.86 * max(1, mx1 - mx0) or bh > 0.86 * max(1, my1 - my0):
                    continue
                local = np.zeros(dark_m.shape, np.uint8)
                cv2.drawContours(local, [cnt], -1, 1, -1)
                piece = np.zeros((h, w), np.uint8)
                piece[my0:my1, mx0:mx1] = local
                draw_smooth_outline(ink, piece, 12, 2)
    return ink


def clothing_ink(bgr, person, faces):
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    if person is None:
        return np.zeros((h, w), np.uint8)
    # Flatten hard enough that plaid, weave and pores disappear, while collars,
    # pockets and large prints stay as closed regions.
    small = cv2.resize(bgr, (max(8, w // 16), max(8, h // 16)), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 13, 140, 140)
    try:
        small = cv2.edgePreservingFilter(small, flags=1, sigma_s=80, sigma_r=0.70)
    except Exception:
        pass
    small = cv2.pyrMeanShiftFiltering(small, 28, 64, maxLevel=2)
    flat = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    labels = photo_ops._quantize_labels(flat, 3, person)
    labels = photo_ops._smooth_labels(photo_ops._merge_small_labels(labels, max(900, int(0.028 * h * w))), 41)
    regions = photo_ops._region_ink(labels)
    face = face_ellipse((h, w), faces, 0.10)
    regions[face > 0] = 0
    dens = cv2.boxFilter((regions > 0).astype(np.float32), -1, (41, 41))
    regions[dens > 0.10] = 0
    regions = remove_small(regions, 420, 90)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cloth_probe = (person > 0) & (face == 0)
    if np.any(cloth_probe):
        high = cv2.absdiff(raw_gray, cv2.GaussianBlur(raw_gray, (0, 0), 4.5))
        texture = float(np.median(high[cloth_probe]))
        n_reg, _, _, _ = cv2.connectedComponentsWithStats((regions > 0).astype(np.uint8), 8)
        # Repeating cloth such as plaid is texture, not a printable region.
        # Stripe energy: repeating horizontal or vertical cloth is texture.
        cloth_u8 = cloth_probe.astype(np.uint8)
        gx = np.abs(cv2.Sobel(raw_gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(raw_gray, cv2.CV_32F, 0, 1, ksize=3))
        stripe = 0.0
        if np.any(cloth_probe):
            stripe = float(max(np.median(gx[cloth_probe]), np.median(gy[cloth_probe])))
        # Count compact contrast islands on the raw cloth. Repeating plaid
        # squares survive flattening and must not become printable regions.
        raw_contrast = cv2.absdiff(raw_gray, cv2.medianBlur(raw_gray, 21))
        islands = ((raw_contrast >= 18) & cloth_probe).astype(np.uint8)
        n_isl, _, isl_stats, _ = cv2.connectedComponentsWithStats(islands, 8)
        compact = 0
        for i in range(1, n_isl):
            area = int(isl_stats[i, cv2.CC_STAT_AREA])
            if 40 <= area <= 0.04 * h * w:
                compact += 1
        textured = texture >= 3.2 or n_reg > 8 or stripe >= 11.0 or compact >= 8
        plaid = compact >= 8 and (stripe >= 11.0 or n_reg > 8 or texture >= 5.5)
        if textured:
            # Plaid seams are texture. Keep the collar and large prints only.
            regions[:] = 0
    else:
        textured = False
        plaid = False
    # Neckline and collar: clothing that meets photographed skin.
    # Close the skin mask first so light plaid squares are not traced as holes.
    skin = skin_mask(bgr, faces)
    cloth = ((person > 0) & (face == 0)).astype(np.uint8)
    skin_closed = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    skin_closed = cv2.morphologyEx(skin_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    neck_skin = ((person > 0) & (skin_closed > 0)).astype(np.uint8)
    neck = cv2.morphologyEx(neck_skin, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    neck[cv2.dilate(cloth, np.ones((11, 11), np.uint8)) == 0] = 0
    if faces:
        chin = max(int(f["box"][3]) for f in faces)
        neck[: max(0, chin - int(0.04 * h))] = 0
        neck[min(h, chin + int(0.20 * h)) :] = 0
    neck = remove_small(neck, 40, 28)
    neck = keep_long(neck, max(24, int(0.05 * w)))
    # Large high-contrast graphics such as a printed heart or race bib.
    # Use the photograph, not the flattened cloth, so a white print survives.
    raw_contrast = cv2.absdiff(raw_gray, cv2.medianBlur(raw_gray, 31))
    contrast = np.maximum(cv2.absdiff(gray, cv2.medianBlur(gray, 31)), raw_contrast)
    graphics = ((contrast >= 22) & (cloth > 0)).astype(np.uint8)
    graphics = cv2.morphologyEx(graphics, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    graphics = cv2.morphologyEx(graphics, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    g_ink = np.zeros((h, w), np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(graphics, 8)
    blobs = []
    cloth_area = max(1, int(cloth.sum()))
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < max(160, int(0.006 * h * w)) or area > 0.16 * h * w:
            continue
        fill = area / float(max(1, bw * bh))
        # A plaid shirt lights up as one sprawling contrast field. A heart or
        # race bib is a compact print that does not cover the whole torso.
        if fill < 0.34:
            continue
        if bw > 0.62 * w or bh > 0.48 * h:
            continue
        if area > 0.42 * cloth_area:
            continue
        # Plaid squares are compact and similar. A heart or bib is larger.
        if textured and area < max(900, int(0.016 * h * w)) and max(bw, bh) < 0.22 * max(h, w):
            continue
        blobs.append((area, i))
    blobs.sort(reverse=True)
    # Repeating similar blobs are plaid squares, not a printed graphic.
    if len(blobs) >= 3 and blobs[0][0] < 2.2 * blobs[1][0]:
        textured = True
        regions[:] = 0
        blobs = []
    elif plaid:
        # Plaid contrast is not a print. Unique bright graphics are recovered below.
        blobs = []
    keep_n = 2 if textured else 3
    for _area, i in blobs[:keep_n]:
        draw_smooth_outline(g_ink, (cc == i).astype(np.uint8), 40, 2)
    # White prints on a darker shirt, such as hearts or a race bib, survive
    # even when contrast blobs merge into the weave.
    if int(g_ink.sum()) < 40:
        shirt_vals = raw_gray[cloth > 0]
        if shirt_vals.size:
            shirt_med = float(np.median(shirt_vals))
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            bright = (
                ((hsv[:, :, 1] < 52) & (hsv[:, :, 2] > 168) & (raw_gray >= min(245, shirt_med + 28)))
                & (cloth > 0)
            ).astype(np.uint8)
            bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            bn, bcc, bstats, _ = cv2.connectedComponentsWithStats(bright, 8)
            prints = []
            for i in range(1, bn):
                area = int(bstats[i, cv2.CC_STAT_AREA])
                bw = int(bstats[i, cv2.CC_STAT_WIDTH])
                bh = int(bstats[i, cv2.CC_STAT_HEIGHT])
                if area < max(420, int(0.006 * h * w)) or area > 0.18 * h * w:
                    continue
                if bw > 0.62 * w or bh > 0.46 * h:
                    continue
                fill = area / float(max(1, bw * bh))
                if fill < 0.32:
                    continue
                prints.append((area, i))
            prints.sort(reverse=True)
            if prints and (len(prints) == 1 or prints[0][0] >= 1.6 * prints[1][0] or (
                len(prints) == 2 and prints[1][0] >= 0.40 * prints[0][0]
            )):
                keep_prints = prints[:2] if len(prints) >= 2 and prints[1][0] >= 0.40 * prints[0][0] else prints[:1]
                if len(prints) >= 3 and prints[2][0] >= 0.35 * prints[0][0]:
                    keep_prints = []
                # Repeating light plaid squares are not a printed graphic.
                # Two large similar prints, such as a pair of hearts, stay.
                if plaid and len(prints) >= 3:
                    keep_prints = []
                elif plaid and len(prints) == 2 and prints[0][0] < max(900, int(0.012 * h * w)):
                    keep_prints = []
                for _area, i in keep_prints:
                    draw_smooth_outline(g_ink, (bcc == i).astype(np.uint8), 40, 2)
    ink = np.maximum(regions, neck)
    ink = np.maximum(ink, g_ink)
    if ink.any():
        ink = skeleton(ink)
        n_ink, cc_ink, stats_ink, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
        if n_ink > 12:
            cleaned = np.zeros_like(ink)
            for i in range(1, n_ink):
                span = max(int(stats_ink[i, cv2.CC_STAT_WIDTH]), int(stats_ink[i, cv2.CC_STAT_HEIGHT]))
                area = int(stats_ink[i, cv2.CC_STAT_AREA])
                if span >= int(0.10 * w) or area >= int(0.008 * h * w):
                    cleaned[cc_ink == i] = 1
            ink = np.maximum(cleaned, g_ink)
            ink = np.maximum(ink, neck)
    if plaid:
        # Drop leftover plaid islands. Collar, pocket and large prints stay.
        n_left, cc_left, stats_left, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
        cleaned = np.zeros_like(ink)
        for i in range(1, n_left):
            span = max(int(stats_left[i, cv2.CC_STAT_WIDTH]), int(stats_left[i, cv2.CC_STAT_HEIGHT]))
            area = int(stats_left[i, cv2.CC_STAT_AREA])
            if span >= int(0.16 * w) or area >= int(0.012 * h * w):
                cleaned[cc_left == i] = 1
        ink = np.maximum(cleaned, neck)
        ink = np.maximum(ink, g_ink)
    return ink


def closeup_person(bgr, faces):
    """Close-up heads fill the frame. Keep the whole photographed face and hair."""
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    skin = skin_mask(bgr, faces)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    person = np.zeros((h, w), np.uint8)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        # The YuNet box already covers a close-up head. A tight ellipse eats the cheek.
        head = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            head,
            ((x0 + x1) // 2, int(np.clip(y0 + 0.52 * fh, 0, h - 1))),
            (max(8, int(0.78 * fw)), max(8, int(0.92 * fh))),
            0, 0, 360, 1, -1,
        )
        head[max(0, y0 - int(0.08 * fh)): min(h, y1 + int(0.06 * fh)),
             max(0, x0 - int(0.10 * fw)): min(w, x1 + int(0.10 * fw))] = 1
        samples = ycrcb[max(0, y0 + int(0.30 * fh)): min(h, y0 + int(0.62 * fh)),
                        max(0, x0 + int(0.22 * fw)): min(w, x1 - int(0.22 * fw))]
        loose = skin.copy()
        if samples.size:
            med = np.median(samples.reshape(-1, 3), axis=0)
            dist = np.abs(ycrcb[:, :, 1].astype(np.int16) - int(med[1])) + np.abs(ycrcb[:, :, 2].astype(np.int16) - int(med[2]))
            loose = np.maximum(loose, (dist <= 42).astype(np.uint8))
        zone = np.zeros((h, w), np.uint8)
        zone[0: min(h, y1 + int(0.08 * fh)), max(0, x0 - int(0.18 * fw)): min(w, x1 + int(0.18 * fw))] = 1
        le, re = face["lms"][0], face["lms"][1]
        eye_y = int(min(float(le[1]), float(re[1])))
        eye_dist = float(np.linalg.norm(re - le))
        fy0 = max(0, eye_y - int(0.28 * eye_dist))
        fy1 = max(fy0 + 2, eye_y - int(0.10 * eye_dist))
        fx0 = max(0, int(min(float(le[0]), float(re[0])) + 0.12 * eye_dist))
        fx1 = min(w, int(max(float(le[0]), float(re[0])) - 0.12 * eye_dist))
        fore = gray[fy0:fy1, fx0:fx1]
        ref = float(np.median(fore)) if fore.size else 120.0
        hair_thr = min(150.0, max(42.0, ref - 12.0))
        hair = ((gray <= hair_thr) & (zone > 0) & (loose == 0)).astype(np.uint8)
        hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=2)
        keep = ((loose > 0) | (hair > 0)).astype(np.uint8)
        keep[head == 0] = 0
        pale = (
            (keep > 0)
            & (loose == 0)
            & (hair == 0)
            & (
                ((hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 130))
                | ((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 18) & (gray > 88))
            )
        )
        keep[pale] = 0
        person = np.maximum(person, keep)
        person = np.maximum(person, ((loose > 0) & (head > 0)).astype(np.uint8))
        person = np.maximum(person, hair)
    person = photo_ops._fill_holes(person)
    largest = photo_ops._largest_component(person)
    if largest is None:
        return None
    return photo_ops._smooth_mask(largest, 2.4)


def repair_person(bgr, faces, person):
    """Keep the torso GrabCut already found. Close-up cleanup must not eat clothing."""
    cv2, np = _cv2_np()
    h, w = bgr.shape[:2]
    face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
    x0, y0, x1, y1 = face["box"]
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    # A large face is not a close-up when the torso is still in frame.
    closeup = ((h - y1) / float(h) < 0.12) and (fw * fh > 0.18 * h * w)
    if closeup:
        built = closeup_person(bgr, faces)
        if built is not None and float(built.mean()) > 0.12:
            person = built
            # Drop pale background that the close-up mask still kept beside the cheek.
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            gray_c = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            skin_c = skin_mask(bgr, faces)
            leak = (person > 0) & (skin_c == 0) & (gray_c > 150) & (hsv[:, :, 1] < 70)
            person[leak] = 0
            # Green or pale bokeh beside a close-up cheek is not part of the head.
            hsv_c = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            side_leak = (
                (person > 0)
                & (skin_c == 0)
                & (gray_c > 80)
                & (hsv_c[:, :, 0] >= 30)
                & (hsv_c[:, :, 0] <= 95)
                & (hsv_c[:, :, 1] > 16)
            )
            person[side_leak] = 0
    torso = grabcut_with_torso(bgr, faces)
    if person is None:
        person = torso
    elif torso is not None and not closeup:
        below_now = float(person[min(h - 1, y1):].mean()) if y1 < h else 0.0
        below_torso = float(torso[min(h - 1, y1):].mean()) if y1 < h else 0.0
        if below_torso > below_now + 0.04:
            person = np.maximum(person, torso)
        # Prefer a fuller GrabCut body when cleanup ate the arms or head.
        grab = photo_ops._grabcut_mask(bgr, faces)
        if grab is not None and float(grab.mean()) > float(person.mean()) + 0.05:
            face_cov = float(grab[y0:y1, x0:x1].mean()) if grab[y0:y1, x0:x1].size else 0.0
            if face_cov >= 0.42:
                person = np.maximum(person, grab)
    if person is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    skin = skin_mask(bgr, faces)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        zone = np.zeros((h, w), np.uint8)
        zone[0: min(h, y1 + int(0.08 * fh)), max(0, x0 - int(0.62 * fw)): min(w, x1 + int(0.62 * fw))] = 1
        hang0 = min(h - 1, max(0, y1 - int(0.06 * fh)))
        hang1 = min(h, y1 + int(0.70 * fh))
        zone[hang0:hang1, max(0, x0 - int(0.80 * fw)): min(w, x0 + int(0.20 * fw))] = 1
        zone[hang0:hang1, max(0, x1 - int(0.20 * fw)): min(w, x1 + int(0.80 * fw))] = 1
        le, re = face["lms"][0], face["lms"][1]
        eye_y = int(min(float(le[1]), float(re[1])))
        eye_dist = float(np.linalg.norm(re - le))
        fy0 = max(0, eye_y - int(0.28 * eye_dist))
        fy1 = max(fy0 + 2, eye_y - int(0.10 * eye_dist))
        fx0 = max(0, int(min(float(le[0]), float(re[0])) + 0.12 * eye_dist))
        fx1 = min(w, int(max(float(le[0]), float(re[0])) - 0.12 * eye_dist))
        fore = blur[fy0:fy1, fx0:fx1]
        ref = float(np.median(fore)) if fore.size else 120.0
        hair = ((blur <= min(150.0, max(48.0, ref - 10.0))) & (zone > 0) & (skin == 0)).astype(np.uint8)
        hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        touch = cv2.dilate(person, np.ones((21, 21), np.uint8))
        hair[touch == 0] = 0
        person = np.maximum(person, hair)
    if fh < 0.28 * h:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        legs = (
            ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 100) & (hsv[:, :, 1] > 28) & (hsv[:, :, 2] > 28))
            | ((skin > 0) & (np.arange(h)[:, None] > y1))
        ).astype(np.uint8)
        legs[: max(0, y1)] = 0
        # Grow downward from the torso so shorts and legs stay attached.
        grown_legs = legs.copy()
        for _ in range(8):
            touch = cv2.dilate(np.maximum(person, grown_legs), np.ones((21, 21), np.uint8))
            grown_legs = np.maximum(grown_legs, ((legs > 0) & (touch > 0)).astype(np.uint8))
        person = np.maximum(person, grown_legs)
    person = photo_ops._fill_holes(person)
    largest = photo_ops._largest_component(person)
    if largest is None:
        return person
    return photo_ops._smooth_mask(largest, 2.2)


def _drop_mask_leaks(bgr, mask, faces, skin):
    """Remove background blobs that GrabCut or close-up growing kept."""
    cv2, np = _cv2_np()
    h, w = mask.shape
    out = (mask > 0).astype(np.uint8)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark_hair = (gray <= 78).astype(np.uint8)
    border = np.zeros((h, w), np.uint8)
    border[0, :] = 1
    border[-1, :] = 1
    border[:, 0] = 1
    border[:, -1] = 1
    pale = ((hsv[:, :, 2] > 145) & (hsv[:, :, 1] < 110) & (skin == 0) & (dark_hair == 0) & (out > 0)).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(pale, 8)
    for i in range(1, n):
        comp = cc == i
        if np.any(comp & (border > 0)):
            out[comp] = 0
    if faces:
        face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        head = np.zeros((h, w), np.uint8)
        cv2.ellipse(head, ((x0 + x1) // 2, int(y0 + 0.48 * fh)), (max(8, int(0.62 * fw)), max(8, int(0.78 * fh))), 0, 0, 360, 1, -1)
        leak = (
            (out > 0)
            & (skin == 0)
            & (dark_hair == 0)
            & (gray >= 118)
            & (np.arange(h)[:, None] < min(h, y1 + int(0.18 * fh)))
        )
        leak[head == 0] = False
        out[leak] = 0
        side = (
            (out > 0)
            & (skin == 0)
            & (dark_hair == 0)
            & (gray >= 108)
            & (np.arange(h)[:, None] < min(h - 1, y1 + int(0.08 * fh)))
            & ((np.arange(w)[None, :] < max(0, x0 - int(0.04 * fw))) | (np.arange(w)[None, :] > min(w - 1, x1 + int(0.04 * fw))))
        )
        out[side] = 0
        closeup = fw * fh > 0.18 * h * w
        if closeup:
            wall = (out > 0) & (skin == 0) & (dark_hair == 0) & (hsv[:, :, 2] > 130) & (hsv[:, :, 1] < 100)
            out[wall] = 0
    out = photo_ops._fill_holes(out)
    largest = photo_ops._largest_component(out)
    return largest if largest is not None else mask


def grow_person(bgr, person, faces):
    cv2, np = _cv2_np()
    if person is None:
        return None
    h, w = person.shape
    grown = (person > 0).astype(np.uint8)
    skin = skin_mask(bgr, faces)
    touch = cv2.dilate(grown, np.ones((23, 23), np.uint8))
    add = skin.copy()
    add[touch == 0] = 0
    grown = np.maximum(grown, add)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.2)
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)
        zone = np.zeros((h, w), np.uint8)
        zone[0: min(h, y1 + int(0.08 * fh)), max(0, x0 - int(0.62 * fw)): min(w, x1 + int(0.62 * fw))] = 1
        hang0 = min(h - 1, max(0, y1 - int(0.06 * fh)))
        hang1 = min(h, y1 + int(0.70 * fh))
        zone[hang0:hang1, max(0, x0 - int(0.80 * fw)): min(w, x0 + int(0.20 * fw))] = 1
        zone[hang0:hang1, max(0, x1 - int(0.20 * fw)): min(w, x1 + int(0.80 * fw))] = 1
        vals = blur[(zone > 0) & (grown > 0)]
        if vals.size < 30:
            vals = blur[zone > 0]
        if vals.size < 30:
            continue
        hair = ((blur <= max(48, int(np.percentile(vals, 42)))) & (zone > 0) & (skin == 0)).astype(np.uint8)
        hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
        touch = cv2.dilate(grown, np.ones((15, 15), np.uint8))
        hair[touch == 0] = 0
        hair = photo_ops._largest_component(np.maximum(grown, hair))
        if hair is None:
            hair = grown
        hair = ((hair > 0) & (grown == 0)).astype(np.uint8)
        grown = np.maximum(grown, hair)
        local_std = cv2.blur(blur.astype(np.float32) ** 2, (9, 9)) - cv2.blur(blur.astype(np.float32), (9, 9)) ** 2
        bokeh = (blur >= 128) & (local_std < 90) & (skin == 0) & (hair == 0)
        # Bright clothing is not background bokeh. Only strip smooth highlights beside the head.
        bokeh[min(h, y1 + int(0.08 * fh)):, :] = False
        grown[bokeh] = 0
        closeup = ((h - y1) / float(h) < 0.12) and ((x1 - x0) * (y1 - y0) > 0.18 * h * w)
        if closeup:
            head = np.zeros((h, w), np.uint8)
            cv2.ellipse(head, ((x0 + x1) // 2, int(y0 + 0.50 * fh)), (max(8, int(0.78 * fw)), max(8, int(0.92 * fh))), 0, 0, 360, 1, -1)
            keep = ((skin > 0) | (hair > 0) | (grown > 0)).astype(np.uint8)
            head[keep == 0] = 0
            grown = np.maximum(grown, head)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            pale_bg = (
                (hsv[:, :, 1] < 120)
                & (hsv[:, :, 2] > 145)
                & (skin == 0)
                & (hair == 0)
            )
            grown[pale_bg] = 0
            bright = (blur >= 150) & (skin == 0) & (hair == 0)
            grown[bright] = 0
    grown = _drop_mask_leaks(bgr, grown, faces, skin)
    grown = photo_ops._fill_holes(grown)
    grown = photo_ops._largest_component(grown)
    if grown is None:
        return person
    face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
    x0, y0, x1, y1 = face["box"]
    if (y1 - y0) < 0.28 * h:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        legs = (
            ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 100) & (hsv[:, :, 1] > 28))
            | (skin > 0)
        ).astype(np.uint8)
        legs[: max(0, y1)] = 0
        grown_legs = np.zeros_like(legs)
        seed = cv2.dilate(grown, np.ones((31, 31), np.uint8))
        grown_legs[((legs > 0) & (seed > 0))] = 1
        for _ in range(8):
            touch = cv2.dilate(np.maximum(grown, grown_legs), np.ones((21, 21), np.uint8))
            grown_legs = np.maximum(grown_legs, ((legs > 0) & (touch > 0)).astype(np.uint8))
        grown = np.maximum(grown, grown_legs)
        # Green shorts and dark legs sit below a jersey that GrabCut often stops at.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        shorts = ((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] > 28) & (hsv[:, :, 2] > 36)).astype(np.uint8)
        dark_leg = ((gray_l < 96) & (skin == 0)).astype(np.uint8)
        lower = np.maximum(shorts, dark_leg)
        lower[: max(0, y1)] = 0
        grown_lower = np.zeros_like(lower)
        seed = cv2.dilate(grown, np.ones((35, 35), np.uint8))
        grown_lower[(lower > 0) & (seed > 0)] = 1
        for _ in range(10):
            touch = cv2.dilate(np.maximum(grown, grown_lower), np.ones((25, 25), np.uint8))
            grown_lower = np.maximum(grown_lower, ((lower > 0) & (touch > 0)).astype(np.uint8))
        grown = np.maximum(grown, grown_lower)
        # Blue track is background. Anything else under the jersey that touches
        # the torso is a photographed leg, short, or shoe.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        track = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40)
        gray_b = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        shorts = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] > 30) & (hsv[:, :, 2] > 30)
        dark_leg = (gray_b < 105) & (~track)
        body = ((shorts | dark_leg | (skin > 0)) & (~track) & (np.arange(h)[:, None] >= max(0, y1 - int(0.04 * fh)))).astype(np.uint8)
        band = np.where(grown[min(h - 1, max(0, y1))] > 0)[0]
        if band.size:
            pad = max(12, int(0.28 * (int(band.max()) - int(band.min()) + 1)))
            body[:, : max(0, int(band.min()) - pad)] = 0
            body[:, min(w, int(band.max()) + pad) :] = 0
        grown_body = np.zeros_like(body)
        seed = cv2.dilate(grown, np.ones((41, 41), np.uint8))
        grown_body[(body > 0) & (seed > 0)] = 1
        for _ in range(16):
            touch = cv2.dilate(np.maximum(grown, grown_body), np.ones((27, 27), np.uint8))
            grown_body = np.maximum(grown_body, ((body > 0) & (touch > 0)).astype(np.uint8))
        grown = np.maximum(grown, grown_body)
        # Blue track between the legs is background. Keep dark photographed legs.
        track_gap = track & (gray_b >= 70) & (skin == 0) & (np.arange(h)[:, None] >= max(0, y1))
        grown[track_gap] = 0
        grown = photo_ops._fill_holes(grown)
        grown[track_gap] = 0
        # Keep the photographed gap between the legs. Filling it turns the
        # runner into a single taper.
        gap = ((track) & (np.arange(h)[:, None] >= max(0, y1 + int(0.35 * (h - y1))))).astype(np.uint8)
        grown[gap > 0] = 0
        largest = photo_ops._largest_component(grown)
        if largest is not None:
            grown = largest
    # A crown cut by the frame stays inside the person mask.
    if faces:
        face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        x0, y0, x1, y1 = face["box"]
        if y0 <= 2 or float(grown[0, max(0, x0): min(w, x1)].mean()) > 0.15:
            grown[0:2, max(0, x0 - 4): min(w, x1 + 4)] = np.maximum(
                grown[0:2, max(0, x0 - 4): min(w, x1 + 4)],
                grown[2:4, max(0, x0 - 4): min(w, x1 + 4)],
            )
    return photo_ops._smooth_mask(grown, 2.2)


def person_mask(bgr, faces):
    cv2, np = _cv2_np()
    skin = skin_mask(bgr, faces)
    h, w = bgr.shape[:2]
    face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
    x0, y0, x1, y1 = face["box"]
    cands = [
        photo_ops._pick_subject(bgr, faces),
        photo_ops._grabcut_mask(bgr, faces),
        photo_ops._chroma_mask(bgr),
        grabcut_with_torso(bgr, faces),
    ]
    best = None
    best_score = -1.0
    for mask in cands:
        if mask is None:
            continue
        fill = float(mask.mean())
        if fill < 0.08 or fill > 0.93:
            continue
        roi = mask[y0:y1, x0:x1]
        face_cov = float(roi.mean()) if roi.size else 0.0
        if face_cov < 0.42:
            continue
        ys, _xs = np.where(mask > 0)
        bottom = float(ys.max()) / float(h) if ys.size else 0.0
        skin_cov = float(((mask > 0) & (skin > 0)).sum()) / float(max(1, int((skin > 0).sum())))
        below = mask[min(h - 1, y1): h, max(0, x0 - int(0.7 * (x1 - x0))): min(w, x1 + int(0.7 * (x1 - x0)))]
        torso = float(below.mean()) if below.size else 0.0
        if (y1 - y0) < 0.28 * h:
            # Full-body shots: a mask that keeps the legs beats a tight face crop.
            score = 1.2 * face_cov + 1.0 * skin_cov + 1.8 * bottom + 1.3 * torso
        else:
            score = 1.5 * face_cov + 1.2 * skin_cov + 0.7 * bottom + 0.9 * torso
        if score > best_score:
            best_score = score
            best = mask
    if best is None:
        best = grabcut_with_torso(bgr, faces)
    if best is not None and (y1 - y0) < 0.28 * h:
        chroma = photo_ops._chroma_mask(bgr)
        if chroma is not None:
            face_cov = float(chroma[y0:y1, x0:x1].mean()) if chroma[y0:y1, x0:x1].size else 0.0
            if face_cov >= 0.55 and float(chroma[min(h - 1, y1):].mean()) > float(best[min(h - 1, y1):].mean()) + 0.03:
                best = np.maximum(best, chroma)
    if best is not None:
        touch = cv2.dilate(best, np.ones((19, 19), np.uint8))
        extra = ((skin > 0) & (touch > 0)).astype(np.uint8)
        if float(np.maximum(best, extra).mean()) < 0.92:
            best = np.maximum(best, extra)
    return grow_person(bgr, best, faces)


def silhouette_ink(person):
    cv2, np = _cv2_np()
    h, w = person.shape
    ink = np.zeros((h, w), np.uint8)
    mask = photo_ops._smooth_mask(person, 2.6)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0] - 1, 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1] - 1, 0, h - 1)
        if abs(cv2.contourArea(pts.reshape(-1, 1, 2))) < 0.008 * h * w:
            continue
        if len(pts) >= 8:
            span = max(3, min(15, len(pts) // 28))
            sm = pts.astype(np.float32)
            src = sm.copy()
            for i in range(len(pts)):
                idx = [(i + k) % len(pts) for k in range(-span, span + 1)]
                sm[i] = src[idx].mean(axis=0)
            pts = np.round(sm).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.polylines(ink, [pts], True, 1, 2, lineType=cv2.LINE_AA)
    grad = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ink = np.maximum(ink, grad)
    # A head or shoulder cut by the frame still needs a closed outline.
    ink[0, :] = np.maximum(ink[0, :], mask[0, :])
    ink[-1, :] = np.maximum(ink[-1, :], mask[-1, :])
    ink[:, 0] = np.maximum(ink[:, 0], mask[:, 0])
    ink[:, -1] = np.maximum(ink[:, -1], mask[:, -1])
    # Close-up heads sit on the frame. A 1px border disappears in print resize.
    if float(mask[0, :].mean()) > 0.20:
        ink[0:2, :] = np.maximum(ink[0:2, :], mask[0:1, :])
    if float(mask[-1, :].mean()) > 0.20:
        ink[-2:, :] = np.maximum(ink[-2:, :], mask[-1:, :])
    if float(mask[:, 0].mean()) > 0.20:
        ink[:, 0:2] = np.maximum(ink[:, 0:2], mask[:, 0:1])
    if float(mask[:, -1].mean()) > 0.20:
        ink[:, -2:] = np.maximum(ink[:, -2:], mask[:, -1:])
    return ink


def person_lineart(bgr: np.ndarray, faces: list[dict], detail: str = "normal") -> tuple[np.ndarray, np.ndarray | None]:
    """Return (ink mask, person mask) for a photo that contains faces."""
    cv2, np = _cv2_np()
    cv2.setRNGSeed(0)
    h, w = bgr.shape[:2]
    person = repair_person(bgr, faces, person_mask(bgr, faces))
    if person is not None:
        hair = hair_mask(bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), faces, person)
        hair = hair & cv2.dilate(person, np.ones((13, 13), np.uint8))
        person = np.maximum(person, hair)
        person = photo_ops._fill_holes(person)
        largest = photo_ops._largest_component(person)
        if largest is not None:
            person = photo_ops._smooth_mask(largest, 2.2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = np.zeros((h, w), np.uint8)
    ink = np.maximum(ink, clothing_ink(bgr, person, faces))
    ink = np.maximum(ink, hair_ink(bgr, gray, faces, person))
    ink = np.maximum(ink, beard_ink(gray, faces))
    ink = np.maximum(ink, face_ink(bgr, faces))
    if person is not None:
        sil = silhouette_ink(person)
        ink = np.maximum(ink, sil)
        if float(person.mean()) < 0.97:
            dil = cv2.dilate(person, np.ones((15, 15), np.uint8))
            ink[dil == 0] = 0
            ink = np.maximum(ink, sil)
    ink = remove_small(ink, 8 if detail == "detailed" else 10, 7)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    # Face contours are redrawn after cleanup so lids and lips are not erased.
    ink = np.maximum(ink, face_ink(bgr, faces))
    if person is not None:
        ink = np.maximum(ink, silhouette_ink(person))
        if float(person.mean()) < 0.97:
            dil = cv2.dilate(person, np.ones((15, 15), np.uint8))
            ink[dil == 0] = 0
            ink = np.maximum(ink, silhouette_ink(person))
            ink = np.maximum(ink, face_ink(bgr, faces))
    if detail == "simple":
        kept = face_ink(bgr, faces)
        ink = remove_small(ink, 18, 14)
        ink = np.maximum(ink, kept)
    return ink, person
