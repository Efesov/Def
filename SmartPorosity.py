"""RedUsersLab 1.5.5.4 · Алексей Ефесов. Visual proposals only."""

from decimal import Decimal, InvalidOperation
import math
import cv2
import numpy as np

ANGLE = np.arange(36)[:, None] * np.pi / 36
Z = np.arange(-19, 20)
U, V = np.cos(ANGLE), np.sin(ANGLE)
PATHS = [
    (22 + np.rint(Z * V + d * U).astype(int), 22 + np.rint(Z * U - d * V).astype(int))
    for d in range(-2, 3)
]


def ridge(a, x, y, sensitivity):
    """Test continuity across the peak along 36 axes, allowing small lateral drift."""
    b = a[max(0, y - 22) : y + 23, max(0, x - 22) : x + 23]
    if b.shape != (45, 45):
        return False
    b = cv2.GaussianBlur(b, (0, 0), 1.25)
    r = b - cv2.GaussianBlur(b, (0, 0), 4)
    peak = float(r[21:24, 21:24].mean())
    if peak <= 0:
        return True
    paths = np.maximum.reduce([r[p] for p in PATHS])
    continuity = np.partition(paths, 9, axis=1)[:, 9].max() / peak
    if continuity > (0.105, 0.16, 0.32)[sensitivity]:
        return True
    # Strongly oriented texture alone is insufficient to reject a compact peak.
    dy, dx = np.gradient(b)
    lo, hi = np.linalg.eigvalsh(np.cov([dy.ravel(), dx.ravel()]))
    if (
        sensitivity != 2
        and continuity > 0
        and min(x, y, a.shape[0] - 1 - y, a.shape[1] - 1 - x) >= 40
    ):
        patch = cv2.GaussianBlur(a[y - 40 : y + 41, x - 40 : x + 41], (0, 0), 1.25)
        gy, gx = np.gradient(patch)
        small, large = np.linalg.eigvalsh(np.cov([gx.ravel(), gy.ravel()]))
        if large > 4 * small and peak < 4 * r.std():
            return True
    return bool(continuity > 0.075 and hi > 4 * lo and sensitivity != 2)


def separated(low, x, y, i, j, noise):
    """Keep neighbouring peaks only if a real saddle separates them."""
    if math.hypot(x - i, y - j) < 5:
        return False
    xx = np.rint(np.linspace(x, i, 13)).astype(int)
    yy = np.rint(np.linspace(y, j, 13)).astype(int)
    valley = low[yy, xx].min()
    return min(low[y, x], low[j, i]) - valley > 1.6 * max(noise[y, x], noise[j, i])


def groups(boxes, scale=0):
    """Provisional neighbourhoods. Distance settings are UI heuristics only."""
    step = float(scale or 0)
    limit = 4.0 / step if step > 0 else 34.0
    centres = np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes])
    todo = list(range(len(boxes)))
    result = []
    while todo:
        members = [todo.pop(0)]
        for idx in members:
            for j in todo[:]:
                if np.linalg.norm(centres[idx] - centres[j]) <= limit:
                    members.append(j)
                    todo.remove(j)
        if len(members) < 3:
            result.extend(("Aa", [boxes[j]]) for j in members)
            continue
        p = centres[members]
        p -= p.mean(axis=0)
        v = p @ np.linalg.svd(p, full_matrices=False)[2].T
        span = np.ptp(v[:, 0])
        chain = span >= 0.95 * limit and abs(v[:, 1]).max() < min(
            0.09 * limit, 0.08 * span
        )
        result.append(("Ab" if chain else "Ac", [boxes[j] for j in members]))
    return result


def readings(text):
    """One row per physically distinct pore. Integer micrometres avoid boundary drift."""
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            pos, size = map(Decimal, line.replace(",", ".").split())
            if not (0 <= pos <= 10000000 and 0 < size <= 100000):
                raise ValueError()
            pair = [int(x * 1000) for x in (pos, size)]
            if any(Decimal(i) / 1000 != x for i, x in zip(pair, (pos, size))):
                raise ValueError()
        except (ValueError, InvalidOperation, OverflowError):
            raise ValueError(
                f"Строка {n}. Введите координату и размер в мм, до 3 знаков после запятой."
            ) from None
        rows.append(pair)
    return rows


def maximum100(rows):
    """Maximum over half-open linear windows, no wrapping at the seam origin."""
    ordered = sorted(rows)
    best = None
    left = total = 0
    for right, (pos, size) in enumerate(ordered):
        total += size
        while pos - ordered[left][0] >= 100000:
            total -= ordered[left][1]
            left += 1
        if best is None or total > best[0]:
            best = (total, ordered[left][0], right - left + 1)
    return best
