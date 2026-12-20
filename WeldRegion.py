"""Experimental search bands in original pixel coordinates. No defect labels."""

import cv2
import numpy as np


def runs(mask):
    change = np.diff(np.r_[0, mask, 0])
    return list(zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)))


def tube(image):
    # Find a pipe with background on both sides. A local increase in projected
    # diameter supplies a starting point for the two branches of the ellipse.
    h, w = image.shape
    valid = image < 0.65
    best = None
    for l, r in runs(valid.mean(0) > 0.91):
        if r - l < 0.12 * w or r - l > 0.84 * w or l < 0.025 * w or r > 0.975 * w:
            continue
        middle = (l + r) // 2
        if min(np.median(image[:, :l]), np.median(image[:, r:])) < 0.68:
            continue
        if np.mean(valid[:, middle]) < 0.9:
            continue
        left = middle - np.argmax(~valid[:, middle::-1], axis=1)
        right = middle + np.argmax(~valid[:, middle:], axis=1)
        widths = (right - left).astype(float)
        width = np.median(widths)
        if width < 45:
            continue
        delta = max(5, int(width * 0.19))
        if 2 * delta >= h:
            continue
        smooth = cv2.GaussianBlur(
            widths[:, None], (1, 0), max(1, width * 0.025)
        ).ravel()
        peak = smooth - 0.5 * (np.roll(smooth, delta) + np.roll(smooth, -delta))
        ok = (np.abs(widths - width) < width * 0.07) & (
            np.abs(smooth - widths) < width * 0.01
        )
        ok &= np.roll(ok, delta) & np.roll(ok, -delta)
        ok[:delta] = False
        ok[-delta:] = False
        peak[~ok] = 0
        y = int(peak.argmax())
        score = peak[y] / width
        if score > 0.009 and (best is None or score > best[0]):
            best = score, (left[y] + right[y]) / 2, y, width
    return best


def branches(a, geom):
    _, cx, cy, d = geom
    blur = cv2.GaussianBlur(np.log(a + 0.025), (0, 0), max(1, d * 0.023))
    offset = int(0.11 * d)
    response = 0.5 * (np.roll(blur, offset, 0) + np.roll(blur, -offset, 0)) - blur
    response[:offset] = response[-offset:] = 0
    tracks = []
    for direction in [-1, 1]:
        t = np.linspace(-0.37, 0.37, 61)
        yy = np.arange(round(0.043 * d), round(0.32 * d)) * direction + cy
        yy = yy[(yy >= 0) & (yy < len(a))]
        if len(yy) < 4:
            return []
        vals = response[
            yy[:, None], np.clip(np.rint(cx + t * d).astype(int), 0, a.shape[1] - 1)
        ]
        rows = yy[vals.argmax(0)]
        good = vals.max(0) > 0.022
        for _ in range(3):
            if good.sum() < 20 or np.ptp(t[good]) < 0.34:
                return []
            poly = np.polyfit(t[good], rows[good], 2)
            good &= np.abs(rows - np.polyval(poly, t)) < 0.065 * d
        if good.sum() < 20:
            return []
        u = np.linspace(-0.445, 0.445, 55)
        curve = cy + direction * np.clip(
            direction * (np.polyval(poly, u) - cy), 0.012 * d, 0.32 * d
        )
        tracks.append((cx + u * d, curve, d * 0.116))
    return tracks


def stripe(a, wide=False):
    # Search for a persistent ridge across many columns, allowing tilt and curvature.
    h, w = a.shape
    if w < h * 0.72:
        return None
    scale = max(1.0, min(h, w) / 120.0)
    z = cv2.resize(
        a, (max(1, round(w / scale)), round(h / scale)), interpolation=cv2.INTER_AREA
    )
    m, n = z.shape
    k = max(3, round((0.06 if wide else 0.10) * min(m, n)))
    smooth = cv2.GaussianBlur(np.log(z + 0.025), (0, 0), k * 0.2)
    response = 0.5 * (np.roll(smooth, k, 0) + np.roll(smooth, -k, 0)) - smooth
    response[:k] = response[-k:] = 0
    x = np.arange(n)
    best = None
    for slope in np.arange(-0.36, 0.361, 0.02):
        shift = np.rint((x - n / 2) * slope).astype(int)
        indices = np.arange(m)[:, None] + shift
        values = response[np.clip(indices, 0, m - 1), x]
        votes = np.minimum(
            0.07 if wide else 0.28, np.maximum(0, values - (0.018 if wide else 0.038))
        ).mean(1)
        score = float(votes.max())
        if best is None or score > best[0]:
            best = score, shift + votes.argmax()
    score, line = best
    if score < (0.022 if wide else 0.026):
        return None
    ys = np.clip(line + np.arange(-k // 2, k // 2 + 1)[:, None], 0, m - 1)
    peaks = ys[response[ys, x].argmax(0), x]
    keep = response[peaks, x] > (0.031 if wide else 0.055)
    for _ in range(3):
        if keep.sum() < n * 0.26:
            return None
        fit = np.polyfit(x[keep], peaks[keep], 2)
        keep &= np.abs(peaks - np.polyval(fit, x)) < k * 0.45
    if keep.sum() < n * 0.26:
        return None
    support = np.convolve(keep.astype(float), np.ones(11) / 11, "same") > 0.36
    start, end = max(runs(support), key=lambda p: p[1] - p[0], default=(0, 0))
    if end - start < n * 0.26:
        return None
    if wide and end - start < 0.65 * n:
        return None
    if (wide or end - start > 0.90 * n) and keep.mean() > 0.68:
        start, end = 0, n
    u = np.linspace(max(0, start - k * 0.45), min(n, end + k * 0.45), 64)
    return score, [
        (u * w / n, (np.polyval(fit, u) + 0.5) * h / m, 0.097 * min(m, n) * h / m)
    ]


def locate(raw, photo):
    """Output (vertical, list of (longitudinal samples, centres, half width))."""
    h, w = raw.shape
    if min(h, w) < 96 or max(h, w) > min(h, w) * 12:
        return None
    factor = min(1.0, 1280 / max(h, w))
    a = cv2.resize(
        raw.astype(np.float32),
        (round(w * factor), round(h * factor)),
        interpolation=cv2.INTER_AREA,
    )
    lo, hi = np.percentile(a, [0.5, 99.5])
    if not hi > lo:
        return None
    a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    if photo == "MONOCHROME2":
        a = 1 - a
    choices = []
    for vertical, b in [(False, a), (True, a.T)]:
        geom = tube(b)
        if geom:
            pair = branches(b, geom)
            if pair:
                choices.append((1 + geom[0], vertical, pair))
        single = stripe(b)
        if b.shape[1] > 1.45 * b.shape[0] and (
            not single or np.ptp(single[1][0][0]) < 0.62 * b.shape[1]
        ):
            single = stripe(b, True) or single
        if single:
            choices.append((single[0], vertical, single[1]))
    if not choices:
        return None
    _, vertical, tracks = max(choices, key=lambda p: p[0])
    sx, sy = w / a.shape[1], h / a.shape[0]
    if vertical:
        sx, sy = sy, sx
    return vertical, [(x * sx, y * sy, width * sy) for x, y, width in tracks]
