"""Photo-traced facial contours for coloring pages.

CPU only. Uses YuNet landmarks already bundled with photo_ops.
Eyelids, brows, nose and lips are followed as smooth ridges on the
photograph. Search windows are never drawn as boxes, and no cartoon
stamps are added.
"""
from __future__ import annotations

CV2_MISSING_RU = "для раскрасок установите opencv-python-headless"


def _cv2_np():
    """Load OpenCV/numpy only inside photo-ops that need them."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(CV2_MISSING_RU) from exc
    return cv2, np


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


def face_gray(bgr, dark=False):
    cv2, np = _cv2_np()
    x = cv2.bilateralFilter(bgr, 9, 32, 32)
    try:
        x = cv2.edgePreservingFilter(x, flags=1, sigma_s=24, sigma_r=0.18)
    except Exception:
        pass
    x = cv2.bilateralFilter(x, 7, 18, 18)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.2 if dark else 1.40, tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    return np.clip(guided_filter(g, g, 4, 0.004) * 255, 0, 255).astype(np.uint8)


def is_dark_face(gray, faces):
    cv2, np = _cv2_np()
    h, w = gray.shape
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        roi = gray[max(0, y0): min(h, y1), max(0, x0): min(w, x1)]
        if roi.size and float(np.median(roi)) < 108:
            return True
    return False


def viterbi_ridge(cost, smooth=1.8, max_step=2):
    """Follow a horizontal ridge. cost is HxW, lower is better."""
    cv2, np = _cv2_np()
    h, w = cost.shape
    inf = 1e9
    dp = np.full((h, w), inf, np.float32)
    prev = np.zeros((h, w), np.int16)
    dp[:, 0] = cost[:, 0]
    step = max(1, int(max_step))
    for x in range(1, w):
        for y in range(h):
            y0 = max(0, y - step)
            y1 = min(h, y + step + 1)
            trans = dp[y0:y1, x - 1] + float(smooth) * np.abs(np.arange(y0, y1) - y)
            j = int(np.argmin(trans))
            dp[y, x] = float(cost[y, x]) + float(trans[j])
            prev[y, x] = y0 + j
    out = np.zeros(w, np.int32)
    out[-1] = int(np.argmin(dp[:, -1]))
    for x in range(w - 1, 0, -1):
        out[x - 1] = prev[out[x], x]
    return out


def smooth_ys(ys, k=5):
    cv2, np = _cv2_np()
    src = ys.astype(np.float32)
    out = src.copy()
    span = max(1, int(k))
    for i in range(len(ys)):
        out[i] = float(np.median(src[max(0, i - span): min(len(ys), i + span + 1)]))
    src = out.copy()
    for i in range(len(ys)):
        out[i] = float(np.mean(src[max(0, i - span): min(len(ys), i + span + 1)]))
    return np.round(out).astype(np.int32)


def fit_poly_ys(ys, deg=3):
    """Replace a traced ridge with a smooth photographed curve."""
    cv2, np = _cv2_np()
    src = np.asarray(ys, np.float32)
    if src.size < 6:
        return np.round(src).astype(np.int32)
    xs = np.arange(src.size, dtype=np.float32)
    order = int(min(max(1, deg), max(1, src.size // 8)))
    coef = np.polyfit(xs, src, order)
    fitted = np.polyval(coef, xs)
    # Keep the fit from drifting off the photographed ridge.
    fitted = 0.72 * fitted + 0.28 * src
    return np.round(fitted).astype(np.int32)


def draw_span(ink, ys, x0, y0, a, b, thickness=2):
    cv2, np = _cv2_np()
    if b - a < 4:
        return
    pts = np.stack([np.arange(a, b + 1) + x0, ys[a:b + 1] + y0], 1).astype(np.int32)
    cv2.polylines(ink, [pts], False, 1, max(1, int(thickness)), lineType=cv2.LINE_AA)


def iris_center(blur, eye, eye_dist):
    """Darkest photographed iris near the YuNet eye landmark."""
    cv2, np = _cv2_np()
    h, w = blur.shape
    cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
    r = max(6, int(0.16 * eye_dist))
    x0, x1 = max(0, cx - r), min(w, cx + r)
    y0, y1 = max(0, cy - r), min(h, cy + r)
    roi = blur[y0:y1, x0:x1]
    fallback_r = max(3, int(0.055 * eye_dist))
    if roi.size < 8:
        return cx, cy, fallback_r
    yy, xx = np.ogrid[: roi.shape[0], : roi.shape[1]]
    near = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2 <= (0.12 * eye_dist) ** 2
    masked = roi.astype(np.int16).copy()
    masked[~near] = 255
    sy, sx = np.unravel_index(int(np.argmin(masked)), masked.shape)
    seed = int(roi[sy, sx])
    disk = (xx - sx) ** 2 + (yy - sy) ** 2 <= (0.10 * eye_dist) ** 2
    blob = ((roi <= min(250, seed + 18)) & disk).astype(np.uint8)
    ys, xs = np.where(blob > 0)
    if ys.size < 4:
        return cx, cy, fallback_r
    ir = max(3, int(0.5 * (xs.max() - xs.min() + ys.max() - ys.min()) / 2.0))
    ir = int(np.clip(ir, 3, max(4, int(0.11 * eye_dist))))
    return int(xs.mean() + x0), int(ys.mean() + y0), ir


def longest_run(flags):
    cv2, np = _cv2_np()
    idx = np.where(flags)[0]
    if idx.size == 0:
        return None
    best = (int(idx[0]), int(idx[0]))
    start = prev = int(idx[0])
    for item in idx[1:]:
        item = int(item)
        if item == prev + 1:
            prev = item
            continue
        if prev - start > best[1] - best[0]:
            best = (start, prev)
        start = prev = item
    if prev - start > best[1] - best[0]:
        best = (start, prev)
    return best


def eye_span(roi, upper, lower):
    cv2, np = _cv2_np()
    good = []
    med = float(np.median(roi))
    for x in range(roi.shape[1]):
        yu, yl = int(upper[x]), int(lower[x])
        if yl < yu:
            yu, yl = yl, yu
        if yl - yu < 1:
            good.append(False)
            continue
        band = roi[yu: yl + 1, x]
        good.append(float(np.min(band)) < med - 6 or (yl - yu) >= 2)
    run = longest_run(np.array(good))
    if run is None or run[1] - run[0] < 5:
        return 0, roi.shape[1] - 1
    return max(0, run[0] - 1), min(roi.shape[1] - 1, run[1] + 1)


def _fill_missing(ys, valid):
    cv2, np = _cv2_np()
    xs = np.where(valid)[0]
    if xs.size == 0:
        return ys
    out = ys.copy()
    for x in range(len(ys)):
        if valid[x]:
            continue
        j = int(xs[np.argmin(np.abs(xs - x))])
        out[x] = ys[j]
    return out


def _lid_curves_from_photo(roi, mid, eye_dist, ir=None):
    """Upper and lower lid margins around the photographed iris.

    The dark iris is not the eye opening. Walk out from the iris until the
    lid meets the lighter eyelid, so open eyes stay open and a squint stays
    a squint.
    """
    cv2, np = _cv2_np()
    h, w = roi.shape
    if ir is None:
        ir = max(3, int(0.055 * eye_dist))
    ir = max(3, int(ir))
    upper = np.zeros(w, np.int32)
    lower = np.zeros(w, np.int32)
    valid = np.zeros(w, bool)
    up_lim = max(ir + 2, int(0.12 * eye_dist))
    lo_lim = max(ir + 2, int(0.10 * eye_dist))
    for x in range(w):
        y_up0 = max(0, mid - up_lim - 3)
        y_lo1 = min(h - 1, mid + lo_lim + 3)
        cheek_bits = []
        if mid - up_lim > y_up0:
            cheek_bits.append(roi[y_up0: mid - up_lim, x])
        if y_lo1 > mid + lo_lim:
            cheek_bits.append(roi[mid + lo_lim: y_lo1 + 1, x])
        if cheek_bits:
            cheek = float(np.median(np.concatenate(cheek_bits)))
        else:
            cheek = float(np.median(roi[:, x]))
        interior = float(np.min(roi[max(0, mid - ir): min(h, mid + ir + 1), x]))
        thr = min(cheek - 11.0, interior + 38.0)
        yu = int(mid)
        while yu > max(0, mid - up_lim) and float(roi[yu, x]) <= thr:
            yu -= 1
        yl = int(mid)
        while yl < min(h - 1, mid + lo_lim) and float(roi[yl, x]) <= thr:
            yl += 1
        if yl - yu >= max(3, int(0.65 * ir)):
            upper[x] = yu
            lower[x] = yl
            valid[x] = True
    if int(valid.sum()) < max(6, w // 8):
        return None
    upper = _fill_missing(upper, valid)
    lower = _fill_missing(lower, valid)
    upper = fit_poly_ys(smooth_ys(upper, 5), 2)
    lower = fit_poly_ys(smooth_ys(lower, 5), 2)
    # The iris has to fit inside the drawn opening. Lashes must not pinch it.
    floor = max(int(1.85 * ir), int(0.086 * eye_dist), 5)
    ceil = max(floor + 2, int(0.22 * eye_dist))
    for x in range(w):
        opened = int(lower[x] - upper[x])
        if opened < floor:
            mid_y = 0.5 * (float(upper[x]) + float(lower[x]))
            upper[x] = int(round(mid_y - 0.48 * floor))
            lower[x] = int(round(mid_y + 0.52 * floor))
        elif opened > ceil:
            extra = opened - ceil
            upper[x] = int(upper[x] + extra // 3)
            lower[x] = int(lower[x] - (extra - extra // 3))
        upper[x] = int(np.clip(upper[x], 0, h - 2))
        lower[x] = int(np.clip(lower[x], upper[x] + 2, h - 1))
    return upper, lower, valid


def _tight_lid_fallback(blur, gy, ix, iy, ir, eye_dist):
    """Follow lids in a short band around the iris when the dark opening is weak."""
    cv2, np = _cv2_np()
    h, w = blur.shape
    rw = max(10, int(0.26 * eye_dist))
    x0, x1 = max(0, ix - rw), min(w, ix + rw)
    up_span = max(4, int(0.08 * eye_dist))
    lo_span = max(3, int(0.07 * eye_dist))
    uy0 = max(0, iy - ir - up_span)
    uy1 = max(uy0 + 2, iy - max(1, ir // 3))
    ly0 = min(h - 2, iy + max(1, ir // 3))
    ly1 = min(h, iy + ir + lo_span)
    if x1 - x0 < 8 or uy1 - uy0 < 2 or ly1 - ly0 < 2:
        return None
    up_roi = blur[uy0:uy1, x0:x1]
    lo_roi = blur[ly0:ly1, x0:x1]
    up_cost = up_roi.astype(np.float32) + 0.22 * np.maximum(0.0, -gy[uy0:uy1, x0:x1])
    lo_cost = lo_roi.astype(np.float32) + 0.22 * np.maximum(0.0, gy[ly0:ly1, x0:x1])
    upper = smooth_ys(viterbi_ridge(up_cost, 3.2, 1), 14) + uy0
    lower = smooth_ys(viterbi_ridge(lo_cost, 3.2, 1), 14) + ly0
    for x in range(len(upper)):
        upper[x] = int(np.clip(upper[x], max(0, iy - ir - up_span), iy - max(1, ir // 4)))
        lower[x] = int(np.clip(lower[x], iy + max(1, ir // 4), min(h - 1, iy + ir + lo_span)))
        if lower[x] < upper[x] + 2:
            lower[x] = min(h - 1, upper[x] + 2)
    return upper, lower, x0


def lids_and_iris(gray, face):
    """Trace photographed lids around the iris. Search bands stay on the eye."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    blur = cv2.GaussianBlur(gray, (0, 0), max(0.8, 0.010 * eye_dist))
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    thick = 2 if eye_dist >= 70 else 1
    for eye in (le, re):
        ix, iy, ir = iris_center(blur, eye, eye_dist)
        rw = max(12, int(0.30 * eye_dist))
        rh = max(8, int(0.17 * eye_dist))
        x0, x1 = max(0, ix - rw), min(w, ix + rw)
        y0, y1 = max(0, iy - rh), min(h, iy + rh)
        roi = blur[y0:y1, x0:x1]
        if roi.shape[0] < 6 or roi.shape[1] < 8:
            continue
        curves = _lid_curves_from_photo(roi, iy - y0, eye_dist, ir)
        if curves is not None:
            upper, lower, valid = curves
            upper = upper + y0
            lower = lower + y0
        else:
            fallback = _tight_lid_fallback(blur, gy, ix, iy, ir, eye_dist)
            if fallback is None:
                continue
            upper, lower, x0 = fallback
            upper = fit_poly_ys(upper, 2)
            lower = fit_poly_ys(lower, 2)
            valid = np.ones(len(upper), bool)
            x1 = x0 + len(upper)
        # Photographed lids stay open enough for the iris. Lashes must not
        # pinch the opening into a scribble.
        open_floor = max(5, int(1.75 * ir), int(0.084 * eye_dist))
        for x in range(len(upper)):
            if lower[x] - upper[x] < open_floor:
                mid_y = 0.5 * (float(upper[x]) + float(lower[x]))
                upper[x] = int(round(mid_y - 0.48 * open_floor))
                lower[x] = int(round(mid_y + 0.52 * open_floor))
            upper[x] = int(np.clip(upper[x], 0, h - 1))
            lower[x] = int(np.clip(lower[x], 0, h - 1))
        cx_local = int(np.clip(ix - x0, 0, len(upper) - 1))
        half = max(8, int(0.26 * eye_dist))
        a = max(0, cx_local - half)
        b = min(len(upper) - 1, cx_local + half)
        open_h = lower.astype(np.int32) - upper.astype(np.int32)
        mid_open = int(np.median(open_h[max(0, cx_local - 3): min(len(open_h), cx_local + 4)]))
        min_open = max(3, int(0.42 * max(3, mid_open)))
        while a < cx_local - 4 and (open_h[a] < min_open or (a < len(valid) and not valid[min(a, len(valid) - 1)])):
            a += 1
        while b > cx_local + 4 and (open_h[b] < min_open or (b < len(valid) and not valid[min(b, len(valid) - 1)])):
            b -= 1
        if b - a < 6:
            a, b = max(0, cx_local - half), min(len(upper) - 1, cx_local + half)
        span = max(1, b - a)
        taper = max(2, int(0.10 * span))
        upper = upper.copy()
        lower = lower.copy()
        mid_open = max(3, int(np.median(open_h[a:b + 1])))
        for x in range(a, b + 1):
            edge = min(x - a, b - x)
            t = min(1.0, edge / float(taper))
            # Corners narrow, but the photographed opening stays visible.
            t = 0.72 + 0.28 * t
            mid_y = 0.5 * (float(upper[x]) + float(lower[x]))
            upper[x] = int(round(mid_y - t * (mid_y - float(upper[x]))))
            lower[x] = int(round(mid_y + t * (float(lower[x]) - mid_y)))
        draw_span(ink, upper, x0, 0, a, b, thick)
        draw_span(ink, lower, x0, 0, a, b, thick)
        iris = iris_from_photo(blur, (ix, iy), eye_dist)
        if iris.any():
            mask = np.zeros((h, w), np.uint8)
            for x in range(a, b + 1):
                yu = int(min(upper[x], lower[x]))
                yl = int(max(upper[x], lower[x]))
                pad = 2 if (yl - yu) < 6 else 1
                mask[max(0, yu - pad): min(h, yl + pad + 1), x0 + x] = 1
            iris[mask == 0] = 0
            if thick > 1:
                iris = cv2.dilate(iris, np.ones((2, 2), np.uint8))
                iris[mask == 0] = 0
            ink = np.maximum(ink, iris)
    return ink


def _iris_blob(roi, lx, ly, eye_dist):
    """Grow the photographed iris from the darkest pixel near the eye landmark."""
    cv2, np = _cv2_np()
    if roi.size < 10:
        return None
    yy, xx = np.ogrid[: roi.shape[0], : roi.shape[1]]
    near = (xx - lx) ** 2 + (yy - ly) ** 2 <= (0.13 * eye_dist) ** 2
    if not np.any(near):
        return None
    masked = roi.astype(np.int16).copy()
    masked[~near] = 255
    seed_y, seed_x = np.unravel_index(int(np.argmin(masked)), masked.shape)
    seed_val = int(roi[seed_y, seed_x])
    # Keep growth inside a disk so dark lashes do not swallow the iris.
    disk = (xx - seed_x) ** 2 + (yy - seed_y) ** 2 <= (0.105 * eye_dist) ** 2
    limit_w = max(4, int(0.20 * eye_dist))
    limit_h = max(3, int(0.16 * eye_dist))
    blob = None
    open_k = np.ones((2, 2), np.uint8)
    for extra in (8, 14, 20, 26, 34):
        dark = ((roi <= min(250, seed_val + extra)) & disk).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, open_k)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
        label = int(cc[min(seed_y, cc.shape[0] - 1), min(seed_x, cc.shape[1] - 1)])
        if label <= 0:
            # Opening can lift the seed off the blob. Take the nearest dark component.
            best = None
            for i in range(1, n):
                ys, xs = np.where(cc == i)
                if ys.size == 0:
                    continue
                dist = float(np.min((xs - seed_x) ** 2 + (ys - seed_y) ** 2))
                if best is None or dist < best[0]:
                    best = (dist, i)
            if best is None:
                continue
            label = best[1]
        ww = int(stats[label, cv2.CC_STAT_WIDTH])
        hh = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        if ww > limit_w or hh > limit_h:
            if blob is not None:
                break
            continue
        blob = (cc == label).astype(np.uint8)
        if ww >= 0.06 * eye_dist and hh >= 0.04 * eye_dist:
            break
    if blob is None:
        dark = ((roi <= min(250, seed_val + 22)) & disk).astype(np.uint8)
        if int(dark.sum()) >= 4:
            blob = dark
    return blob


def iris_from_photo(blur, eye, eye_dist):
    cv2, np = _cv2_np()
    h, w = blur.shape
    ink = np.zeros((h, w), np.uint8)
    cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
    rw, rh = max(8, int(0.18 * eye_dist)), max(6, int(0.14 * eye_dist))
    x0, x1 = max(0, cx - rw), min(w, cx + rw)
    y0, y1 = max(0, cy - rh), min(h, cy + rh)
    roi = blur[y0:y1, x0:x1]
    if roi.size < 10:
        return ink
    blob = _iris_blob(roi, cx - x0, cy - y0, eye_dist)
    if blob is None:
        return ink
    # Lashes make a tall blob. Open it so the iris stays compact.
    opened = cv2.morphologyEx(blob, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if int(opened.sum()) >= 4:
        blob = opened
    contours, _ = cv2.findContours(blob * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ink
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) >= 5:
        (ex, ey), (aw, ah), ang = cv2.fitEllipse(cnt)
        # A lash-stretched fit is not an iris. Keep a round photographed iris.
        if max(aw, ah) > 1.45 * max(1.0, min(aw, ah)):
            rad = 0.5 * min(aw, ah)
            aw = ah = max(4.0, rad * 2.0)
            ang = 0.0
            ys, xs = np.where(blob > 0)
            if ys.size:
                ex, ey = float(xs.mean()), float(ys.mean())
        rx = int(np.clip(round(aw / 2), 2, max(2, int(0.085 * eye_dist))))
        ry = int(np.clip(round(ah / 2), 2, max(2, int(0.085 * eye_dist))))
        cv2.ellipse(ink, (int(round(ex + x0)), int(round(ey + y0))), (rx, ry), ang, 0, 360, 1, 1)
        pupil = blob.copy()
        vals = roi[blob > 0]
        if vals.size:
            pupil[roi > int(np.percentile(vals, 38))] = 0
        pn, pcc, pstats, pcents = cv2.connectedComponentsWithStats(pupil, 8)
        best_p = None
        for i in range(1, pn):
            area = int(pstats[i, cv2.CC_STAT_AREA])
            if area < 2:
                continue
            dist = ((float(pcents[i][0]) - (ex)) ** 2 + (float(pcents[i][1]) - (ey)) ** 2) ** 0.5
            if best_p is None or dist < best_p[0]:
                best_p = (dist, i)
        if best_p is not None:
            px = int(round(float(pcents[best_p[1]][0]) + x0))
            py = int(round(float(pcents[best_p[1]][1]) + y0))
            pr = max(1, min(rx, ry) // 2)
            cv2.circle(ink, (px, py), pr, 1, 1)
        else:
            cv2.circle(ink, (int(round(ex + x0)), int(round(ey + y0))), max(1, min(rx, ry) // 2), 1, 1)
    else:
        cnt = cnt + np.array([[[x0, y0]]])
        cv2.drawContours(ink, [cnt], -1, 1, 1)
    return ink


def brow_curves(gray, face):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    for eye in (le, re):
        cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
        y0, y1 = max(0, cy - int(0.34 * eye_dist)), max(2, cy - int(0.12 * eye_dist))
        x0, x1 = max(0, cx - int(0.40 * eye_dist)), min(w, cx + int(0.40 * eye_dist))
        roi = blur[y0:y1, x0:x1]
        if roi.shape[0] < 4 or roi.shape[1] < 8:
            continue
        cost = roi.astype(np.float32)
        if float(np.mean(np.argmin(cost, axis=0) <= 1)) > 0.40:
            cost = cost.copy()
            cost[: max(1, cost.shape[0] // 3)] = 255
        ys = smooth_ys(viterbi_ridge(cost, 2.2, 2), 6)
        med = float(np.median(roi))
        # Brows are darker than the forehead just above the eye, even when the
        # search window also contains hair.
        forehead = float(np.median(roi[: max(1, roi.shape[0] // 3)]))
        pts = [
            (x, int(ys[x]))
            for x in range(len(ys))
            if roi[int(ys[x]), x] <= min(med - 2, forehead - 4)
        ]
        if len(pts) < 7:
            ridge_mean = float(np.mean([roi[int(ys[x]), x] for x in range(len(ys))]))
            # Thick photographed brows can sit well below the window median.
            if ridge_mean < med - 1.5 or ridge_mean < float(np.percentile(roi, 42)) or ridge_mean < forehead - 6:
                pts = [(x, int(ys[x])) for x in range(len(ys))]
            else:
                continue
        best = (0, 0)
        start = 0
        for i in range(1, len(pts) + 1):
            if i == len(pts) or pts[i][0] != pts[i - 1][0] + 1:
                if i - 1 - start > best[1] - best[0]:
                    best = (start, i - 1)
                start = i
        a, b = best
        if b - a < 6:
            continue
        arr = np.array([[pts[i][0] + x0, pts[i][1] + y0] for i in range(a, b + 1)], np.int32)
        arr[:, 1] = fit_poly_ys(smooth_ys(arr[:, 1], 5), 2)
        thick = 2 if eye_dist >= 70 else 1
        cv2.polylines(ink, [arr], False, 1, thick, lineType=cv2.LINE_AA)
        # A second lower-brow stroke reads as a bar on small faces. Keep it only
        # when the photographed brow is thick enough to need both edges.
        if eye_dist >= 110:
            lower_pts = []
            for x, y in pts[a:b + 1]:
                yy = y
                while yy + 1 < roi.shape[0] and roi[yy + 1, x] <= med - 2:
                    yy += 1
                if yy - y >= 3:
                    lower_pts.append([x + x0, yy + y0])
            if len(lower_pts) >= 8:
                low = np.array(lower_pts, np.int32)
                low[:, 1] = smooth_ys(low[:, 1], 5)
                # Keep the lower edge from collapsing onto the lid.
                if float(np.median(low[:, 1] - arr[: len(low), 1])) >= 3:
                    cv2.polylines(ink, [low], False, 1, 1, lineType=cv2.LINE_AA)
    return ink


def mouth_curves(gray, face):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    lm, rm = face["lms"][3], face["lms"][4]
    my = int((float(lm[1]) + float(rm[1])) / 2)
    mw = max(12, int(abs(float(rm[0]) - float(lm[0]))))
    mx = int((float(lm[0]) + float(rm[0])) / 2)
    fh = max(8, face["box"][3] - face["box"][1])
    nx, ny = [int(round(float(v))) for v in face["lms"][2]]
    eye_dist = float(np.linalg.norm(face["lms"][1] - face["lms"][0]))
    # YuNet mouth corners sometimes sit on the cheek or chin. Recenter on the nose.
    # Close-up boxes make fh huge, so the mouth offset follows eye spacing.
    expected_my = ny + int(0.46 * eye_dist)
    if abs(mx - nx) > 0.12 * eye_dist or abs(my - expected_my) > 0.16 * eye_dist or my < ny + int(0.22 * eye_dist):
        mx = nx
        my = expected_my
        mw = max(mw, int(0.78 * eye_dist))
    x0 = max(0, int(mx - 0.70 * mw))
    x1 = min(w, int(mx + 0.70 * mw))
    y0 = max(0, my - int(0.14 * eye_dist))
    y1 = min(h, my + int(0.28 * eye_dist))
    # Teeth keep more contrast on the less-smoothed photograph.
    raw = cv2.GaussianBlur(gray, (0, 0), 0.8)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    roi = blur[y0:y1, x0:x1]
    raw_roi = raw[y0:y1, x0:x1]
    if roi.size < 30:
        return ink
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    mid = int(np.clip(my - y0, 1, roi.shape[0] - 2))
    thick = 2 if eye_dist >= 70 else 1

    def poly(ys):
        cv2, np = _cv2_np()
        return np.stack([np.arange(len(ys)) + x0, ys + y0], 1).astype(np.int32)

    # A photographed smile is a wide bright teeth band, not a thin lip seam.
    # Teeth must be clearly brighter than the lips, including on dark skin.
    lip_guess = float(np.percentile(raw_roi, 30))
    bright = int(max(lip_guess + 28, float(np.percentile(raw_roi, 78))))
    teeth = (raw_roi >= bright).astype(np.uint8)
    # A photographed smile is often split by a dark tooth gap. Close it sideways.
    close_w = 21 if eye_dist >= 90 else 13
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_w, 5)))
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 2)))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(teeth, 8)
    kept_teeth = np.zeros_like(teeth)
    smile = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        cy = int(top + bh / 2)
        if bw < 0.28 * raw_roi.shape[1] or bh < 3 or bh > 0.62 * raw_roi.shape[0] or bw < 1.45 * bh:
            continue
        if abs(cy - mid) > 0.16 * eye_dist:
            continue
        # A closed-mouth lip highlight sits low and is not a teeth band.
        if top + bh >= raw_roi.shape[0] - 2 and cy > mid + 0.06 * eye_dist:
            continue
        blob_vals = raw_roi[cc == i]
        if blob_vals.size == 0 or float(np.median(blob_vals)) < lip_guess + 28:
            continue
        # Teeth sit between darker lips. A chin or lip highlight is bright on one side only.
        above = raw_roi[max(0, top - 5): max(1, top), :]
        below = raw_roi[min(raw_roi.shape[0] - 1, top + bh): min(raw_roi.shape[0], top + bh + 6), :]
        lip_above = float(np.median(above)) if above.size else lip_guess
        lip_below = float(np.median(below)) if below.size else lip_guess
        med_blob = float(np.median(blob_vals))
        if med_blob < lip_above + 14 or med_blob < lip_below + 12:
            continue
        kept_teeth[cc == i] = 1
        dist = abs(cy - mid)
        score = area - 18.0 * dist
        if smile is None or score > smile[0]:
            smile = (score, i, bw, bh)
    if smile is not None and int(kept_teeth.sum()) >= 20:
        # Upper and lower teeth are one photographed smile, not two closed curves.
        blob = cv2.morphologyEx(
            kept_teeth,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, close_w), 9)),
        )
        sm = cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 1.8)
        blob = (sm >= 0.45).astype(np.uint8)
        upper = np.zeros(roi.shape[1], np.int32)
        lower = np.zeros(roi.shape[1], np.int32)
        valid = blob.any(axis=0)
        for x in range(roi.shape[1]):
            ys = np.where(blob[:, x] > 0)[0]
            if ys.size:
                upper[x] = int(ys.min())
                lower[x] = int(ys.max())
        if int(valid.sum()) >= 8:
            upper = fit_poly_ys(smooth_ys(_fill_missing(upper, valid), 6), 2)
            lower = fit_poly_ys(smooth_ys(_fill_missing(lower, valid), 6), 2)
            run = longest_run(valid)
            if run is not None and run[1] - run[0] >= 8:
                draw_span(ink, upper, x0, y0, run[0], run[1], thick)
                draw_span(ink, lower, x0, y0, run[0], run[1], thick)
            # Lip edges sit just outside the photographed teeth.
            reach = max(4, int(0.08 * eye_dist))
            up_cost = np.full(roi.shape, 1e3, np.float32)
            lo_cost = np.full(roi.shape, 1e3, np.float32)
            for x in range(roi.shape[1]):
                yu, yl = int(upper[x]), int(lower[x])
                u0, u1 = max(0, yu - reach), min(roi.shape[0], yu + 1)
                l0, l1 = max(0, yl), min(roi.shape[0], yl + reach + 1)
                if u1 > u0:
                    up_cost[u0:u1, x] = roi[u0:u1, x].astype(np.float32) + 0.15 * gy[u0:u1, x]
                if l1 > l0:
                    lo_cost[l0:l1, x] = roi[l0:l1, x].astype(np.float32) - 0.15 * gy[l0:l1, x]
            lip_u = fit_poly_ys(smooth_ys(viterbi_ridge(up_cost, 2.2, 2), 6), 2)
            lip_l = fit_poly_ys(smooth_ys(viterbi_ridge(lo_cost, 2.2, 2), 6), 2)
            # Lip curves stay on the photographed mouth, not the cheek.
            la = max(0, run[0] - max(4, int(0.06 * eye_dist))) if run is not None else 0
            lb = min(roi.shape[1] - 1, run[1] + max(4, int(0.06 * eye_dist))) if run is not None else roi.shape[1] - 1
            draw_span(ink, lip_u, x0, y0, la, lb, thick)
            draw_span(ink, lip_l, x0, y0, la, lb, thick)
            return ink

    band0 = max(0, mid - max(4, int(0.08 * eye_dist)))
    band1 = min(roi.shape[0], mid + max(5, int(0.09 * eye_dist)))
    cost = np.full(roi.shape, 1e3, np.float32)
    cost[band0:band1] = roi[band0:band1]
    seam = smooth_ys(viterbi_ridge(cost, 1.5, 2), 4)
    up = np.zeros(roi.shape, np.float32)
    lo = np.zeros(roi.shape, np.float32)
    reach = max(6, int(0.10 * eye_dist))
    for x in range(roi.shape[1]):
        sy = int(seam[x])
        for y in range(roi.shape[0]):
            up[y, x] = gy[y, x] + 0.12 * roi[y, x]
            lo[y, x] = -gy[y, x] + 0.12 * roi[y, x]
            if y >= sy:
                up[y, x] += 90
            if y <= sy:
                lo[y, x] += 90
            if abs(y - sy) > reach:
                up[y, x] += 50
                lo[y, x] += 50
    upper = fit_poly_ys(smooth_ys(viterbi_ridge(up, 2.2, 2), 8), 2)
    lower = fit_poly_ys(smooth_ys(viterbi_ridge(lo, 2.2, 2), 8), 2)
    # Keep the lips on the photographed mouth, not the cheek crease.
    left = int(np.clip(min(float(lm[0]), float(rm[0])) - x0 - 0.04 * eye_dist, 0, roi.shape[1] - 1))
    right = int(np.clip(max(float(lm[0]), float(rm[0])) - x0 + 0.04 * eye_dist, 0, roi.shape[1] - 1))
    if right - left < 8:
        left, right = 0, roi.shape[1] - 1
    draw_span(ink, upper, x0, y0, left, right, thick)
    draw_span(ink, lower, x0, y0, left, right, thick)
    seam_vals = np.array([roi[int(seam[x]), x] for x in range(len(seam))])
    lip_vals = np.array([
        roi[int(np.clip((upper[x] + lower[x]) // 2, 0, roi.shape[0] - 1)), x]
        for x in range(len(upper))
    ])
    if float(np.median(lip_vals) - np.median(seam_vals)) > 7:
        draw_span(ink, seam, x0, y0, left, right, thick)
    return ink


def nose_curves(gray, face):
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    le, re = face["lms"][0], face["lms"][1]
    eye_dist = float(np.linalg.norm(re - le))
    nx, ny = [int(round(float(v))) for v in face["lms"][2]]
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    thick = 2 if eye_dist >= 70 else 1
    for side in (-1, 1):
        cx = nx + int(side * 0.09 * eye_dist)
        cy = ny + int(0.03 * eye_dist)
        rw, rh = max(4, int(0.075 * eye_dist)), max(3, int(0.055 * eye_dist))
        x0, x1 = max(0, cx - rw), min(w, cx + rw)
        y0, y1 = max(0, cy - rh), min(h, cy + rh)
        roi = blur[y0:y1, x0:x1]
        if roi.size < 8:
            continue
        dark = (roi <= int(np.percentile(roi, 34))).astype(np.uint8)
        n, cc, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if 2 <= area <= 0.62 * roi.size and (best is None or area > best[0]):
                best = (area, i)
        if best is None:
            # Weak nostrils still sit as the darkest photographed pocket.
            py_l, px_l = np.unravel_index(int(np.argmin(roi)), roi.shape)
            px = int(px_l + x0)
            py = int(py_l + y0)
            rx = max(2, int(0.028 * eye_dist))
            ry = max(1, int(0.018 * eye_dist))
            cv2.ellipse(ink, (px, py), (rx, ry), 0, 0, 360, 1, thick)
            continue
        bw = int(stats[best[1], cv2.CC_STAT_WIDTH])
        bh = int(stats[best[1], cv2.CC_STAT_HEIGHT])
        if bw > 0.92 * roi.shape[1] or bh > 0.92 * roi.shape[0]:
            continue
        # A compact photographed nostril, not the raw dark blob outline.
        rx = int(np.clip(round(0.42 * bw), 2, max(2, int(0.045 * eye_dist))))
        ry = int(np.clip(round(0.38 * bh), 1, max(2, int(0.032 * eye_dist))))
        px = int(round(float(cents[best[1]][0]) + x0))
        py = int(round(float(cents[best[1]][1]) + y0))
        cv2.ellipse(ink, (px, py), (rx, ry), 0, 0, 360, 1, thick)
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    # Nose base sits under the tip, wider than a single dash.
    by0, by1 = max(0, ny + int(0.01 * eye_dist)), min(h, ny + int(0.10 * eye_dist))
    bx0, bx1 = max(0, nx - int(0.20 * eye_dist)), min(w, nx + int(0.20 * eye_dist))
    band = gy[by0:by1, bx0:bx1]
    thick = 2 if eye_dist >= 70 else 1
    if band.size >= 16 and float(np.median(band.max(axis=0))) >= 4.5:
        ys = smooth_ys(viterbi_ridge(-band.astype(np.float32), 2.4, 2), 5)
        pts = np.stack([np.arange(len(ys)) + bx0, ys + by0], 1).astype(np.int32)
        cv2.polylines(ink, [pts], False, 1, thick, lineType=cv2.LINE_AA)
    # Nose bridge from the photographed shadow between the eyes, when it is visible.
    if eye_dist >= 70:
        le, re = face["lms"][0], face["lms"][1]
        eye_y = int(min(float(le[1]), float(re[1])))
        br0, br1 = max(0, eye_y + int(0.06 * eye_dist)), max(2, ny - int(0.01 * eye_dist))
        bx = int(np.clip(nx, 2, w - 3))
        if br1 - br0 >= 8:
            col = blur[br0:br1, max(0, bx - 3): min(w, bx + 4)]
            if col.size:
                ridge = np.argmin(col, axis=1)
                xs = ridge + max(0, bx - 3)
                neigh = blur[max(0, eye_y): min(h, ny), max(0, nx - int(0.18 * eye_dist)): min(w, nx + int(0.18 * eye_dist))]
                if neigh.size and float(np.median(blur[br0:br1, bx])) <= float(np.median(neigh)) - 3:
                    pts = np.stack([xs, np.arange(br0, br1)], 1).astype(np.int32)
                    pts[:, 0] = smooth_ys(pts[:, 0], 4)
                    cv2.polylines(ink, [pts], False, 1, 1, lineType=cv2.LINE_AA)
    return ink


def jaw_curve(gray, face):
    """Follow the photographed chin shadow under the mouth."""
    cv2, np = _cv2_np()
    h, w = gray.shape
    ink = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = face["box"]
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    lm, rm = face["lms"][3], face["lms"][4]
    my = int((float(lm[1]) + float(rm[1])) / 2)
    jy0 = min(h - 3, my + int(0.05 * fh))
    jy1 = min(h, y1 + int(0.08 * fh))
    jx0 = max(0, x0 + int(0.10 * fw))
    jx1 = min(w, x1 - int(0.10 * fw))
    if jy1 - jy0 < 6 or jx1 - jx0 < 12:
        return ink
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    roi = blur[jy0:jy1, jx0:jx1]
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    cost = -np.abs(gy) + 0.03 * roi.astype(np.float32)
    ys = smooth_ys(viterbi_ridge(cost, 2.4, 2), 6)
    edge = np.array([abs(float(gy[int(ys[x]), x])) for x in range(len(ys))])
    if float(np.median(edge)) < 6.0:
        return ink
    pts = np.stack([np.arange(len(ys)) + jx0, ys + jy0], 1).astype(np.int32)
    cv2.polylines(ink, [pts], False, 1, 1, lineType=cv2.LINE_8)
    return ink


def _scale_faces(faces, scale):
    cv2, np = _cv2_np()
    scaled = []
    for face in faces:
        item = dict(face)
        item["box"] = tuple(int(round(float(v) * scale)) for v in face["box"])
        item["lms"] = np.asarray(face["lms"], np.float32) * float(scale)
        scaled.append(item)
    return scaled


def _face_ink_native(bgr, faces):
    cv2, np = _cv2_np()
    raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = face_gray(bgr, dark=is_dark_face(raw, faces))
    ink = np.zeros(gray.shape, np.uint8)
    for face in faces:
        ink = np.maximum(ink, lids_and_iris(gray, face))
        ink = np.maximum(ink, brow_curves(gray, face))
        ink = np.maximum(ink, mouth_curves(gray, face))
        ink = np.maximum(ink, nose_curves(gray, face))
        # Chin outline comes from the head silhouette. A free jaw ridge
        # was climbing cheeks and breaking likeness.
    return ink


def face_ink(bgr, faces):
    cv2, np = _cv2_np()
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
        ink_big = cv2.dilate(ink_big, np.ones((5, 5), np.uint8))
        ink = cv2.resize(ink_big, (w, h), interpolation=cv2.INTER_AREA)
        return (ink > 0).astype(np.uint8)
    return _face_ink_native(bgr, faces)
