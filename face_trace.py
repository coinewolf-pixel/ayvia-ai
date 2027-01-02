"""Photo-traced facial contours for coloring pages.

CPU only. Uses YuNet landmarks already bundled with photo_ops.
Eyes, brows, nose and lips are taken from the photograph: smoothed
edges inside landmark windows, plus iris, nostril and lip contours.
Search windows are never drawn as boxes, and no cartoon stamps are added.
"""
from __future__ import annotations

import cv2
import numpy as np


def guided_filter(guide, src, radius, eps):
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


def face_gray(bgr, dark=False):
    x = cv2.bilateralFilter(bgr, 11, 40, 40)
    try:
        x = cv2.edgePreservingFilter(x, flags=1, sigma_s=26, sigma_r=0.20)
    except Exception:
        pass
    x = cv2.bilateralFilter(x, 9, 20, 20)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.4 if dark else 1.28, tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    return np.clip(guided_filter(g, g, 4, 0.0038) * 255, 0, 255).astype(np.uint8)


def is_dark_face(gray, faces):
    h, w = gray.shape
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        roi = gray[max(0, y0): min(h, y1), max(0, x0): min(w, x1)]
        if roi.size and float(np.median(roi)) < 108:
            return True
    return False


def skeleton(ink):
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


def keep_long(ink, min_span):
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    for i in range(1, n):
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if span >= min_span:
            out[cc == i] = 1
    return out


def drop_roi_borders(ink, band):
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


def drop_lash_ticks(ink, eye_dist):
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    min_span = max(6, int(0.055 * eye_dist))
    for i in range(1, n):
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if max(ww, hh) < min_span and min(ww, hh) <= 5:
            continue
        if hh > 1.7 * ww and ww <= 5 and hh < 0.14 * eye_dist:
            continue
        out[cc == i] = 1
    return out


def drop_short_verticals(ink, max_h):
    n, cc, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = np.zeros_like(ink)
    for i in range(1, n):
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if hh > 1.9 * ww and hh < max_h:
            continue
        out[cc == i] = 1
    return out


def feature_edges(bgr, faces):
    raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = is_dark_face(raw, faces)
    gray = face_gray(bgr, dark=dark)
    fw = 80
    for face in faces:
        fw = max(fw, int(face["box"][2] - face["box"][0]))
    if dark:
        gray = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.bilateralFilter(gray, 7, 18, 18)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.05 if dark else (0.70 if fw > 280 else 0.88))
    if dark:
        fine = (cv2.Canny(blur, 12, 38) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 8, 26) > 0).astype(np.uint8)
        strong = (cv2.Canny(blur, 20, 58) > 0).astype(np.uint8)
    elif fw >= 400:
        fine = (cv2.Canny(blur, 14, 42) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 8, 26) > 0).astype(np.uint8)
        strong = (cv2.Canny(blur, 24, 70) > 0).astype(np.uint8)
    else:
        fine = (cv2.Canny(blur, 11, 34) > 0).astype(np.uint8)
        soft = (cv2.Canny(blur, 7, 22) > 0).astype(np.uint8)
        strong = (cv2.Canny(blur, 18, 54) > 0).astype(np.uint8)
    return gray, blur, strong, fine, soft, fw, dark


def bands_for(shape, face):
    h, w = shape
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    fh = max(8, face["box"][3] - face["box"][1])
    eye = np.zeros((h, w), np.uint8)
    brow = np.zeros((h, w), np.uint8)
    for item in (le, re):
        cx, cy = int(round(float(item[0]))), int(round(float(item[1])))
        cv2.ellipse(
            eye,
            (cx, cy),
            (max(10, int(0.48 * eye_dist)), max(8, int(0.24 * eye_dist))),
            0, 0, 360, 1, -1,
        )
        cv2.ellipse(
            brow,
            (cx, cy - int(0.24 * eye_dist)),
            (max(12, int(0.50 * eye_dist)), max(7, int(0.16 * eye_dist))),
            0, 0, 360, 1, -1,
        )
    nx, ny = [int(round(float(v))) for v in face["lms"][2]]
    nose = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        nose,
        (nx, ny + int(0.01 * fh)),
        (max(10, int(0.30 * eye_dist)), max(10, int(0.16 * fh))),
        0, 0, 360, 1, -1,
    )
    lm, rm = face["lms"][3], face["lms"][4]
    mx = int((float(lm[0]) + float(rm[0])) / 2)
    my = int((float(lm[1]) + float(rm[1])) / 2)
    mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
    mouth = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        mouth,
        (mx, my + int(0.02 * fh)),
        (int(0.66 * mw), max(9, int(0.14 * fh))),
        0, 0, 360, 1, -1,
    )
    return {
        "eye": eye,
        "brow": brow,
        "nose": nose,
        "mouth": mouth,
        "eye_dist": eye_dist,
        "fh": fh,
        "mw": mw,
        "nx": nx,
        "ny": ny,
        "mx": mx,
        "my": my,
    }


def region_edges(src, band, min_span, close=(5, 3)):
    local = src.copy()
    local[band == 0] = 0
    local = drop_roi_borders(local, band)
    if close:
        local = cv2.morphologyEx(
            local, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close)
        )
        local[band == 0] = 0
    return keep_long(local, min_span)


def draw_blob_contour(ink, blob, x0, y0, min_area=4):
    contours, _ = cv2.findContours((blob > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return False
    cnt = max(contours, key=cv2.contourArea)
    if abs(cv2.contourArea(cnt)) < min_area:
        return False
    x, y, bw, bh = cv2.boundingRect(cnt)
    if bw >= blob.shape[1] - 2 and bh >= blob.shape[0] - 2:
        return False
    cnt = cnt + np.array([[[x0, y0]]])
    cv2.drawContours(ink, [cnt], -1, 1, 1)
    return True


def iris_ink(blur, face):
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    for eye in (le, re):
        cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
        rw, rh = max(6, int(0.18 * eye_dist)), max(5, int(0.15 * eye_dist))
        x0, x1 = max(0, cx - rw), min(w, cx + rw)
        y0, y1 = max(0, cy - rh), min(h, cy + rh)
        roi = blur[y0:y1, x0:x1]
        if roi.size < 16:
            continue
        thr = min(int(np.percentile(roi, 32)), int(np.median(roi) - 5))
        dark = (roi <= max(8, thr)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, cc, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
        best = None
        lx, ly = cx - x0, cy - y0
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 5 or ww > 0.28 * eye_dist or hh > 0.24 * eye_dist:
                continue
            if max(ww, hh) / max(1, min(ww, hh)) > 2.5:
                continue
            dist = ((float(cents[i][0]) - lx) ** 2 + (float(cents[i][1]) - ly) ** 2) ** 0.5
            if dist > 0.18 * eye_dist:
                continue
            score = area - 4.0 * dist
            if best is None or score > best[0]:
                best = (score, i)
        if best is None:
            continue
        blob = (cc == best[1]).astype(np.uint8)
        draw_blob_contour(ink, blob, x0, y0, min_area=5)
        pthr = int(np.percentile(roi, 16))
        pupil = (roi <= pthr).astype(np.uint8)
        pupil[blob == 0] = 0
        pupil = cv2.morphologyEx(pupil, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        pn, pcc, pstats, _ = cv2.connectedComponentsWithStats(pupil, 8)
        pbest = None
        for i in range(1, pn):
            area = int(pstats[i, cv2.CC_STAT_AREA])
            if area < 2 or area > 0.50 * max(1, int(blob.sum())):
                continue
            if pbest is None or area > pbest[0]:
                pbest = (area, i)
        if pbest is not None:
            draw_blob_contour(ink, (pcc == pbest[1]).astype(np.uint8), x0, y0, min_area=2)
    return ink


def nostril_ink(blur, face):
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    nx, ny = [int(round(float(v))) for v in face["lms"][2]]
    fh = max(8, face["box"][3] - face["box"][1])
    y0, y1 = max(0, ny - int(0.02 * fh)), min(h, ny + int(0.12 * fh))
    x0, x1 = max(0, nx - int(0.26 * eye_dist)), min(w, nx + int(0.26 * eye_dist))
    roi = blur[y0:y1, x0:x1]
    if roi.size < 16:
        return ink
    dark = (roi <= int(np.percentile(roi, 18))).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, cc, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
    kept = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 3 or area > 0.035 * eye_dist * eye_dist:
            continue
        if ww > 0.16 * eye_dist or hh > 0.10 * fh:
            continue
        kept.append((float(cents[i][0]), i))
    for _cx, i in sorted(kept)[:2]:
        draw_blob_contour(ink, (cc == i).astype(np.uint8), x0, y0, min_area=3)
    return ink


def lip_fallback(blur, face, existing):
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    lm, rm = face["lms"][3], face["lms"][4]
    mx = int((float(lm[0]) + float(rm[0])) / 2)
    my = int((float(lm[1]) + float(rm[1])) / 2)
    mw = max(10, int(abs(float(rm[0]) - float(lm[0]))))
    fh = max(8, face["box"][3] - face["box"][1])
    band = np.zeros((h, w), np.uint8)
    cv2.ellipse(band, (mx, my + int(0.02 * fh)), (int(0.66 * mw), max(9, int(0.14 * fh))), 0, 0, 360, 1, -1)
    if int(existing[band > 0].sum()) >= max(18, int(0.28 * mw)):
        return ink
    y0, y1 = max(0, my - int(0.10 * fh)), min(h, my + int(0.14 * fh))
    x0, x1 = max(0, mx - int(0.62 * mw)), min(w, mx + int(0.62 * mw))
    roi = blur[y0:y1, x0:x1]
    if roi.size < 20:
        return ink
    lips = (roi <= int(np.percentile(roi, 32))).astype(np.uint8)
    lips = cv2.morphologyEx(lips, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5)))
    lips = cv2.morphologyEx(lips, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, cc, stats, cents = cv2.connectedComponentsWithStats(lips, 8)
    best = None
    lx, ly = mx - x0, my - y0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 10 or ww < 0.32 * mw or hh > 0.22 * fh or ww < 1.25 * hh:
            continue
        if ww >= lips.shape[1] - 3 or hh >= lips.shape[0] - 3:
            continue
        dist = ((float(cents[i][0]) - lx) ** 2 + (float(cents[i][1]) - ly) ** 2) ** 0.5
        if dist > 0.28 * mw:
            continue
        if best is None or area - 3 * dist > best[0]:
            best = (area - 3 * dist, i)
    if best is None:
        return ink
    draw_blob_contour(ink, (cc == best[1]).astype(np.uint8), x0, y0, min_area=10)
    return ink


def _scale_faces(faces, scale):
    scaled = []
    for face in faces:
        item = dict(face)
        item["box"] = tuple(int(round(float(v) * scale)) for v in face["box"])
        item["lms"] = np.asarray(face["lms"], np.float32) * float(scale)
        scaled.append(item)
    return scaled


def _face_ink_native(bgr, faces):
    gray, blur, strong, fine, soft, fw, dark = feature_edges(bgr, faces)
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    for face in faces:
        band = bands_for((h, w), face)
        ed = band["eye_dist"]
        eye_src = fine if ed < 220 else strong
        eye = region_edges(eye_src, band["eye"], max(8, int(0.10 * ed)), close=(5, 3))
        eye = drop_lash_ticks(eye, ed)
        brow = region_edges(fine, band["brow"], max(10, int(0.16 * ed)), close=(7, 3))
        nose = region_edges(soft, band["nose"], max(8, int(0.08 * ed)), close=(3, 3))
        nose = drop_short_verticals(nose, max(8, int(0.14 * band["fh"])))
        mouth_src = fine if ed < 260 else strong
        mouth = region_edges(mouth_src, band["mouth"], max(8, int(0.12 * band["mw"])), close=(5, 3))
        part = np.maximum.reduce([
            eye,
            brow,
            nose,
            mouth,
            iris_ink(blur, face),
            nostril_ink(blur, face),
        ])
        part = np.maximum(part, lip_fallback(blur, face, part))
        ink = np.maximum(ink, part)
    if ink.any():
        ink = skeleton(ink)
    return ink


def face_ink(bgr, faces):
    if not faces:
        return np.zeros(bgr.shape[:2], np.uint8)
    dists = [float(np.linalg.norm(face["lms"][1] - face["lms"][0])) for face in faces]
    scale = 1.0
    if dists and min(dists) < 120:
        scale = min(3.4, 140.0 / max(8.0, min(dists)))
    if scale > 1.15:
        h, w = bgr.shape[:2]
        big = cv2.resize(
            bgr,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        ink_big = _face_ink_native(big, _scale_faces(faces, scale))
        ink_big = cv2.dilate(ink_big, np.ones((3, 3), np.uint8))
        ink = cv2.resize(ink_big, (w, h), interpolation=cv2.INTER_AREA)
        return (ink > 0).astype(np.uint8)
    return _face_ink_native(bgr, faces)
