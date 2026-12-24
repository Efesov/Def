"""RedUsersLab 1.5.7.1 — raw GV profiles, region contrast and display filters."""

import SmartRead
import SmartMax
import ReportDraft
import SmartReport
import ProTools
import threading
import weakref
import csv
import hashlib
import json
from datetime import datetime, timezone
import math
import sys
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QPainter,
    QPainterPath, QPolygonF,
    QPixmap,
    QPen,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QMenu,
    QProgressBar,
    QScrollArea,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWidgets import QMessageBox, QInputDialog
import VisionPreview
import VisionClean as clean
import AICenter
import SmartRoot20
if __name__ == "__main__":
    sys.modules["GVTools"] = sys.modules[__name__]
from PySide6.QtCore import QTimer
import WeldRegion
import SmartWeld
import WeldTools
import SmartPorosity as sp
from PySide6.QtWidgets import QCheckBox, QDialog, QPlainTextEdit
import DefectVision as dv
import RedUsersLab as archive
import DefectCards as cards

VERSION = dv.VERSION = archive.VERSION = cards.VERSION = "1.5.7.1"
AICenter.VERSION = AICenter.Atlas.VERSION = VERSION
FILTERS = [
    "Без усиления",
    "Локальный контраст",
    "Мелкие детали",
    "Снижение шума",
    "Шов · обзор",
    "Шов · детали",
    "VISION",
    "VISION PRO · A (прежний)",
    "VISION PRO · B",
    "AI VISION · D (эксп.)",
    "VISION HYBRID",
    *clean.NAMES,
    *SmartMax.NAMES,
]
COLORS = ("#47dfcf", "#ffbf69")
CENTER = Qt.AlignmentFlag.AlignCenter


SIZES = ((20, 55), (55, 20), (15, 15))
WIDTHS = (1, 11, 21)


def snr_raw(raw, x, y, width, height):
    """Diagnostic raw GV statistics. No detector response linearization."""
    if (width, height) not in SIZES or not (
        0 <= x <= raw.shape[1] - width and 0 <= y <= raw.shape[0] - height
    ):
        raise ValueError("Рамка выходит за границы кадра")
    area = raw[y : y + height, x : x + width].astype(np.float64)
    mean = float(area.mean())
    sigma = float(area.std())
    rows = area.T if width > height else area
    spread = rows.std(axis=1)
    median = (
        float(np.median(rows.mean(axis=1) / spread)) if np.all(spread > 0) else None
    )
    return mean, sigma, mean / sigma if sigma > 0 else None, median


def profile(raw, line, width=1):
    """Sample raw pixels using the same floor convention as the image cursor."""
    x, y, a, b = map(float, line)
    length = math.hypot(a - x, b - y)
    h, w = raw.shape
    if not (0 <= x < w and 0 <= a < w and 0 <= y < h and 0 <= b < h and length > 0):
        raise ValueError("Линия вне кадра или нулевой длины")
    n = math.ceil(length) + 1
    xs = np.floor(np.linspace(x, a, n)).astype(np.intp)
    ys = np.floor(np.linspace(y, b, n)).astype(np.intp)
    if width not in WIDTHS:
        raise ValueError("Недопустимая ширина полосы")
    g = raw[ys, xs].astype(np.float64)
    if width > 1:
        counts = np.ones(n, dtype=int)
        xx = np.linspace(x, a, n)
        yy = np.linspace(y, b, n)
        for k in range(-(width // 2), width // 2 + 1):
            if k == 0:
                continue
            u = np.floor(xx - k * (b - y) / length).astype(np.intp)
            v = np.floor(yy + k * (a - x) / length).astype(np.intp)
            valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            g[valid] += raw[v[valid], u[valid]]
            counts += valid
        g /= counts
    return np.linspace(0, length, n), xs, ys, g


def region_stats(raw, rect):
    x, y, a, b = map(int, rect)
    if not (0 <= x < a <= raw.shape[1] and 0 <= y < b <= raw.shape[0]):
        raise ValueError("Выделите прямоугольник в пределах кадра")
    area = raw[y:b, x:a]
    return (
        area.size,
        float(np.mean(area, dtype=np.float64)),
        float(np.std(area, dtype=np.float64)),
    )


def contrast(a, b):
    delta = a[1] - b[1]
    return delta, 100 * abs(delta) / abs(b[1]) if b[1] else None


def cnr(a, b):
    """Descriptive two-ROI metric using population standard deviation of B."""
    if b[0] < 2 or b[2] <= 0:
        return None
    return abs(a[1] - b[1]) / b[2]


def enhance(image, mode, strength):
    """Display-only processing after the engine's windowing. Never write into source."""
    if not mode or not strength:
        return image
    alpha = strength / 100.0
    if mode == 1:
        target = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(12, 8)).apply(image)
    elif mode == 2:
        base = cv2.GaussianBlur(image, (0, 0), 1.6)
        detail = np.clip(cv2.subtract(image, base, dtype=cv2.CV_16S), -16, 16)
        target = cv2.addWeighted(image, 1.0, detail, 1.3, 0, dtype=cv2.CV_8U)
    elif mode == 3:
        target = cv2.bilateralFilter(image, 5, 16, 2.0)
    else:
        raise ValueError("Неизвестный фильтр")
    return cv2.addWeighted(image, 1 - alpha, target, alpha, 0)


def weld_view(raw, photo, limits, settings, base, mode, strength):
    """Blend local structure from native GV into the current view. Display only."""
    if strength <= 0:
        return base
    if mode not in (4, 5):
        raise ValueError("Неизвестный режим шва")
    fine = mode == 5
    # Median absolute difference between adjacent pixels, sampled across the image.
    sample = raw[::5, ::4].astype(np.float32)
    neighbor = raw[::5, 1::4].astype(np.float32)
    diff = sample[:, : neighbor.shape[1]] - neighbor
    sigma = float(np.median(np.abs(diff))) / 0.953872 if diff.size else 0.0
    span = max(float(limits[1] - limits[0]), 1e-10)
    floor = max(sigma, span / 1200)
    sign = (-1 if photo == "MONOCHROME1" else 1) * (-1 if settings["negative"] else 1)
    result = np.empty_like(base)
    # Bounded scratch space for large exposures. Overlap covers all local kernels.
    radius = 10 if fine else 26
    margin = 4 * radius + 16
    h, w = raw.shape
    alpha = min(100, strength) / 100
    for start in range(0, h, 1024):
        for left in range(0, w, 2048):
            end = min(start + 1024, h)
            right = min(left + 2048, w)
            y = max(0, start - margin)
            x = max(0, left - margin)
            block = raw[y : end + margin, x : right + margin].astype(np.float32)
            smooth = cv2.GaussianBlur(block, (0, 0), 0.95 if fine else 1.65)
            # Three box passes approximate a wide Gaussian with no resize seams.
            trend = smooth
            for _ in range(3):
                trend = cv2.blur(trend, (2 * radius + 1,) * 2)
            band = smooth - trend
            broad = cv2.GaussianBlur(band, (0, 0), 1.85 if fine else 3.2)
            residual = band - broad
            noise2 = (floor * (0.62 if fine else 0.43)) ** 2
            band = broad + residual * (
                residual * residual / (residual * residual + noise2)
            )
            # Reduce gain on steep transitions, including labels and edges.
            rms = cv2.blur(band * band, (2 * radius + 1,) * 2)
            z = band / np.sqrt(rms * 0.52 + (floor * (2.1 if fine else 2.65)) ** 2)
            detail = 128 + sign * 98 * np.tanh(z)
            sl = np.s_[start:end, left:right]
            local = detail[start - y : end - y, left - x : right - x]
            # Retain underlying brightness at maximum setting.
            weight = alpha * 0.78
            result[sl] = cv2.addWeighted(
                base[sl], 1 - weight, local, weight, 0, dtype=cv2.CV_8U
            )
    return result


HYBRID = 10
HYBRID_DEFAULTS = (120, 125)


def hybrid_values(fr):
    def read(key, default):
        value = fr.get(key, default)
        return value if type(value) is int and 0 <= value <= 150 else default

    return (
        read("hybrid_long", HYBRID_DEFAULTS[0]),
        read("hybrid_fine", HYBRID_DEFAULTS[1]),
    )


class HybridCache:
    """One read-only exposure per viewer. Never written to the frame record."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entry = None

    def layers(self, strength, raw, photo, limits, settings, window=None):
        opts = {
            k: v
            for k, v in settings.items()
            if k not in ("hybrid_long", "hybrid_fine", "_hybrid_cache")
        }
        key = (photo, tuple(limits), opts, tuple(window or ()), strength)
        with self.lock:
            if self.entry is not None and not raw.flags.writeable:
                ref, old, layers = self.entry
                if ref() is raw and old == key:
                    return layers
                del layers
            self.entry = None
            base = dv.process_image(raw, photo, limits, opts, window)
            overview = weld_view(raw, photo, limits, opts, base, 4, strength)
            layers = VisionPreview.hybrid_layers(
                raw,
                photo,
                base,
                overview,
                strength / 100.0,
                opts.get("negative", False),
            )
            if not raw.flags.writeable and raw.size <= 16_000_000:
                self.entry = weakref.ref(raw), key, layers
            return layers


def render_filtered(mode, strength, *args):
    if mode in SmartMax.MODES and strength:
        return SmartMax.render(args[0], args[1], mode, strength, args[3],
                               lambda: dv.process_image(*args))
    if strength and (mode == clean.MAX or mode in clean.CLEAN):
        raw, photo, limits, settings, *tail = args
        window = tail[0] if tail else None
        opts = {k: settings[k] for k in dv.DEFAULT_SETTINGS if k in settings}
        opts["negative"] = False
        key = () if mode == clean.MAX else (
            tuple(limits), tuple(window or ()), tuple(sorted(opts.items()))
        )

        def overview():
            if mode == clean.MAX:
                return smart_overview(raw, photo)
            return render_filtered(4, 65, raw, photo, limits, opts, window)

        return clean.render(
            raw, photo, mode, strength, settings, overview,
            lambda: dv.process_image(*args), key,
        )
    if mode == HYBRID and strength:
        cache = args[3].get("_hybrid_cache") or HybridCache()
        return VisionPreview.mix_hybrid(
            cache.layers(strength, *args), *hybrid_values(args[3])
        )
    base = dv.process_image(*args)
    if mode == 9:
        return VisionPreview.ai_vision(
            args[0],
            args[1],
            base,
            strength / 100.0,
            negative=args[3].get("negative", False),
        )
    if mode in (7, 8):
        return VisionPreview.vision_pro(
            args[0],
            args[1],
            base,
            strength / 100.0,
            negative=args[3].get("negative", False),
            clarity=mode == 8,
        )
    if mode == 6 and strength:
        return VisionPreview.vision_preview(args[0], args[1], base, strength / 100.0)
    if mode in (4, 5):
        return weld_view(*args[:4], base, mode, strength)
    return enhance(base, mode, strength)


def _feature_weight(plane, minimum):
    """Protect local extrema and edges relative to nearby high frequency variation."""
    low = cv2.GaussianBlur(plane, (17, 17), 2.45)
    diff = cv2.absdiff(plane, low)
    # Winsorize before estimating background fluctuations near isolated points.
    rough = cv2.blur(diff, (21, 21))
    sigma = cv2.blur(np.minimum(diff, rough * 2.35), (21, 21))
    sigma = np.maximum(sigma * 1.28, minimum)
    # An isolated bright/dark point may be just one pixel wide.
    peak = diff / sigma
    sm = cv2.GaussianBlur(plane, (5, 5), 0.8)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=0.125)
    grad = cv2.magnitude(gx, gy)
    avg = cv2.blur(grad, (21, 21))
    score = np.maximum(peak, grad / np.maximum(1.38 * avg, minimum))
    protection = np.clip((score - 1.35) / 1.5, 0.0, 1.0)
    protection *= protection * (3.0 - 2.0 * protection)
    return protection, low


def suppress_grain(image, raw, amount):
    """Optional final display pass. No frame averaging or interpolation between exposures."""
    if not amount:
        return image
    if image.shape != raw.shape or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Неверная геометрия или тип изображения")
    height, width = image.shape
    out = np.empty_like(image)
    # Halo exceeds the combined support of smoothing, noise estimate and dilation.
    pad = 36
    mix = 0.85 * min(100, max(0, int(amount))) / 100.0
    for y in range(0, height, 640):
        for x in range(0, width, 1536):
            top, left = max(0, y - pad), max(0, x - pad)
            bottom, right = min(height, y + 640), min(width, x + 1536)
            block = np.s_[top : bottom + pad, left : right + pad]
            src = image[block].astype(np.float32)
            guard, _ = _feature_weight(raw[block].astype(np.float32), 1.0e-10)
            visible, low = _feature_weight(src, 0.65)
            guard = np.maximum(guard, visible)
            guard = np.maximum(guard, 0.35 * cv2.dilate(guard, None))
            # Bound every correction in display levels, never rewrite the source.
            delta = np.clip(low - src, -18.0, 18.0) * (1.0 - guard) * mix
            dst = np.clip(np.rint(src + delta), 0, 255).astype(np.uint8)
            out[y:bottom, x:right] = dst[
                y - top : bottom - top, x - left : right - left
            ]
    return out


def render_quiet(amount, mode, strength, *args):
    normal = render_filtered(mode, strength, *args)
    return suppress_grain(normal, args[0], amount)


def smart_overview(raw, photo):
    settings = dict(dv.DEFAULT_SETTINGS)
    keys = ("mode", "gamma", "shift", "width", "sharp", "noise", "local")
    settings.update(zip(keys, dv.PROFILES["PRO"]))
    return render_filtered(4, 65, raw, photo, dv.robust_limits(raw), settings)


def render_inside(original, tracks, width, amount, mode, strength, *args):
    processed = render_quiet(amount, mode, strength, *args)
    if not tracks:
        return processed
    return WeldTools.local_image(processed, original, tracks, width)


def number(v):
    return f"{v:.2f}".replace(".", ",") if v is not None else "—"


def export_profile(path, data, scale, frame, index, width=1):
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Выберите расширение .csv")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(
            [
                "Экспозиция",
                "Линия",
                "Расстояние px",
                "Расстояние мм",
                "X px",
                "Y px",
                "GV" if width == 1 else f"Среднее GV, полоса {width} px",
            ]
        )
        for d, x, y, g in zip(*data):
            writer.writerow(
                [
                    frame,
                    index,
                    str(float(d)).replace(".", ","),
                    str(float(d * scale)).replace(".", ",") if scale > 0 else "",
                    int(x),
                    int(y),
                    str(float(g)).replace(".", ","),
                ]
            )


# Local indication review · © Алексей Ефесов
FIELDS = ("", "round", "edge", "centre")
PALETTE = {"pending": "#ffb960", "positive": "#50e5b3", "negative": "#ff818b"}
STATUS = {"pending": "На проверке", "positive": "Подтверждено", "negative": "Отклонено"}
KEY = "indication_reviews_v1"


def review_counts(rows):
    from collections import Counter

    yes = [r for r in rows if r["status"] == "positive"]
    return dict(
        frames=len({r["exposure"] for r in rows}),
        positive=len(yes),
        manual=sum(r["mode"] == "manual" for r in yes),
        negative=sum(r["status"] == "negative" for r in rows),
        classes=dict(Counter(r.get("class_code") or "Без класса" for r in yes)),
    )


def export_file(target, source, stamp, frames, rows):
    """Export a portable manifest. No pixels, local paths or journal data."""
    target = Path(target)
    if target.suffix.lower() != ".json" or target.exists():
        raise ValueError("Укажите новое имя файла .json")
    dv.verify_source(source, stamp)
    sha = hashlib.sha256()
    with open(source, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    dv.verify_source(source, stamp)
    result = dict(
        version=VERSION,
        source=Path(source).name,
        sha256=sha.hexdigest(),
        coordinates="original pixels [x0,y0,x1,y1), exposure starts at 1",
        statistics=review_counts(rows),
        scope="Reviewed suggestions and confirmed manual boxes only. Negative rejects this proposal only. Other pixels are unlabeled.",
        exposures=[
            {k: v for k, v in f.items() if k != "file_pore_ledger"} for f in frames
        ],
        pore_ledger=frames[0].get("file_pore_ledger") if frames else None,
        reviews=rows,
    )
    with target.open("x", encoding="utf-8") as out:
        try:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception:
            out.close()
            target.unlink(missing_ok=True)
            raise
    return len(rows)


def gap_value(line, scale):
    pixels = math.dist(line[:2], line[2:])
    value = pixels * scale
    if not (pixels > 0 and scale > 0 and math.isfinite(value)):
        return None
    return dict(
        line=list(line),
        scale=scale,
        pixels=pixels,
        mm=value,
        range_mm=[1.5, 3.0],
        within_range=1.5 <= value <= 3.0,
        saved_utc=datetime.now(timezone.utc).isoformat(),
    )


def gap_text(gap):
    label = "в диапазоне" if gap["within_range"] else "вне диапазона"
    return (
        f"H = {gap['mm']:.5f} мм · {label}\n"
        f"{gap['pixels']:.2f} px × {gap['scale']:.8f} мм/px\n"
        "Ориентир 1,50–3,00 мм включительно • Сравнение до округления"
    ).replace(".", ",")


def manifest(w):
    frames = []
    rows = []
    for i, (frame, record) in enumerate(zip(w.frames, w.record["frames"]), 1):
        frames.append(
            dict(
                exposure=i,
                width=frame["width"],
                height=frame["height"],
                photo=frame["photo"],
            )
        )
        gap = record.get("thermal_gap")
        if gap and gap["scale"] == record["scale"] and gap["line"] in record["lines"]:
            frames[-1]["manual_gap"] = dict(gap)
        for entry in record.get(KEY, {}).values():
            if entry["status"] in ("positive", "negative"):
                rows.append(dict(entry, exposure=i))
    if frames and w.record.get("pore_ledger_v1"):
        ledger = w.record["pore_ledger_v1"]
        frames[0]["file_pore_ledger"] = dict(
            scope="entire file, manual, linear [start,start+100mm)",
            position_size_um=ledger,
            maximum_sum_start_um_count=sp.maximum100(ledger),
        )
    return frames, rows


def badge(text, color):
    a = QLabel(text)
    a.setStyleSheet("font-size:11px;font-weight:600;color:" + color)
    return a


class Review:
    def __init__(self, w, head, icon):
        self.w = w
        self.v = w.view
        self.v.review = self
        self.active = False
        self.idx = -1
        self.items = []
        self.token = None
        self.toggle = QPushButton("Проверка")
        self.toggle.setIcon(icon("M3 12l6 6 12-13", "#61e3c2"))
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self.open)
        head.insertWidget(head.indexOf(w.gv_button) + 1, self.toggle)
        self.panel = QScrollArea()
        self.panel.setWidgetResizable(True)
        self.panel.setMinimumWidth(264)
        page = QWidget()
        self.panel.setWidget(page)
        w.inspector.layout().addWidget(self.panel)
        self.panel.hide()
        col = QVBoxLayout(page)
        col.setContentsMargins(10, 9, 10, 9)
        col.setSpacing(9)

        def row(*widgets):
            line = QHBoxLayout()
            for item in widgets:
                line.addWidget(item)
            col.addLayout(line)

        title = QLabel("Проверка меток")
        title.setStyleSheet("font-size:18px;font-weight:600;color:#eef6ff")
        row(title, w.button("×", self.toggle.click))
        self.mode = QComboBox()
        self.level = QComboBox()
        for proxy, original in (
            (self.mode, w.screen_mode),
            (self.level, w.sensitivity_mode),
        ):
            proxy.addItems([original.itemText(i) for i in range(original.count())])
            proxy.setCurrentIndex(original.currentIndex())
            proxy.currentIndexChanged.connect(original.setCurrentIndex)
            original.currentIndexChanged.connect(proxy.setCurrentIndex)
            col.addWidget(proxy)
        self.add_box = w.button("+  Обвести вручную", self.start_manual)
        self.add_box.setStyleSheet(
            "QPushButton:enabled{color:#62e8c6;background:#173334;border:1px solid #296661}"
        )
        col.addWidget(self.add_box)
        self.zoom = w.button("К метке", self.focus)
        row(self.zoom, w.button("К шву", w.fit_weld), w.button("Весь кадр", w.fit_view))
        self.summary = QLabel()
        col.addWidget(self.summary)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(5)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet(
            "QProgressBar{border:0;background:#293946} QProgressBar::chunk{background:#52d9b8}"
        )
        col.addWidget(self.progress)
        self.prev = w.button("‹", lambda: self.step(-1))
        self.next = w.button("›", lambda: self.step(1))
        for b in (self.prev, self.next):
            b.setFixedWidth(36)
        self.counter = QLabel()
        self.counter.setAlignment(Qt.AlignCenter)
        row(self.prev, self.counter, self.next)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedHeight(156)
        self.preview.setStyleSheet("background:#090f16;border-radius:6px;color:#90a4bb")
        self.preview.setWordWrap(True)
        col.addWidget(self.preview)
        self.coords = badge("", "#a7bcd1")
        col.addWidget(self.coords)
        self.klass = QComboBox()
        self.klass.addItem("Индикация без класса", None)
        for label in dv.DEFECT_TYPES:
            if label.split()[0] in (
                "Aa",
                "Ab",
                "Ac",
                "Da",
                "Db",
                "Dc",
                "Ea",
                "Eb",
                "Ec",
                "Fa",
                "Fb",
                "Fc",
                "Fd",
                "OTHER",
            ):
                self.klass.addItem(label, label.split()[0])
        self.klass.addItem("H — тепловой зазор", "H")
        col.addWidget(self.klass)
        self.accept = w.button("✓  Подтвердить", lambda: self.decide("positive"))
        self.reject = w.button("×  Отклонить", lambda: self.decide("negative"))
        for b, bg, fg in [
            (self.accept, "#15483f", "#80f4cb"),
            (self.reject, "#482833", "#ffabb0"),
        ]:
            b.setStyleSheet(
                "QPushButton:enabled{background:"
                + bg
                + ";color:"
                + fg
                + ";border:1px solid "
                + bg
                + ";font-weight:bold;padding:7px 4px}QPushButton:hover{border-color:white}"
            )
        row(self.accept, self.reject)
        self.clear = w.button("Снять решение", lambda: self.decide("pending"))
        self.skip = w.button("К новой метке", self.pending)
        row(self.clear, self.skip)
        self.group_only = QCheckBox("Проверять группы Ab / Ac")
        self.group_only.setToolTip(
            "Решение по группе сохраняется отдельно. Отказ не отменяет отдельные поры."
        )
        self.group_only.toggled.connect(lambda _: self.sync())
        col.addWidget(self.group_only)
        self.guard = QCheckBox("Отсекать точки на линиях")
        self.guard.setToolTip(
            "Снимите флажок для повторного поиска без фильтра протяжённых линий."
        )
        self.guard.setChecked(w.suppress_lines.isChecked())
        self.guard.toggled.connect(w.suppress_lines.setChecked)
        w.suppress_lines.toggled.connect(self.guard.setChecked)
        col.addWidget(self.guard)
        self.sum_button = w.button("∑ пор на 100 мм", self.pore_sum)
        col.addWidget(self.sum_button)
        self.note = w.label(
            "ЛКМ — выбор, ПКМ — решение. Класс выберите до подтверждения. Отказ касается только подсказки. Удерживайте пробел на снимке для сверки."
        )
        self.note.setStyleSheet("color:#97abc1;font-size:12px")
        self.totals = w.label()
        self.totals.setStyleSheet(
            "color:#b6dfeb;background:#142332;padding:8px;border-radius:5px"
        )
        col.addWidget(self.totals)
        col.addWidget(self.note)
        col.addStretch()
        self.output = w.button("Экспорт разметки DCM  ·  JSON", self.export)
        col.addWidget(self.output)
        self.sync()

    def pore_sum(self):
        w = self.w
        if w.raw is None or not w.record:
            return
        token = (w.file_token, w.frame_token)
        old = w.record.get("pore_ledger_v1", [])
        dialog = QDialog(w)
        dialog.setWindowTitle("∑ пор · " + w.path.name)
        dialog.setAttribute(Qt.WA_DeleteOnClose, False)
        dialog.finished.connect(dialog.deleteLater)
        dialog.resize(600, 490)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            w.label(
                "Все экспозиции этого файла · одна общая линейная шкала.\n"
                "Одна строка на каждую измеренную пору, включая поры в группах. "
                "Введите координату и размер через пробел, например 345,5  1,2. "
                "Повторы с соседних экспозиций учитывайте один раз. "
                "Замыкание через ноль не учитывается."
            )
        )
        layout.addWidget(w.label(ProTools.summary(w.record)))
        editor = QPlainTextEdit()
        def from_cards():
            rows, skipped = ProTools.readings(w.record)
            if not rows:
                return w.info_message("Нет подтверждённых Aa с координатой и размером для суммы.")
            if editor.toPlainText().strip() and QMessageBox.question(
                dialog,"Заменить список?", "Заменить введённый список измерениями Aa из карточек?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            editor.setPlainText("\n".join(f"{p/1000:.3f}  {v/1000:.3f}" for p,v in rows))
        layout.addWidget(w.button("Заполнить список из карточек Aa", from_cards))
        editor.setPlaceholderText("Координата, мм    Размер, мм")
        editor.setPlainText("\n".join(f"{p/1000:.3f}  {v/1000:.3f}" for p, v in old))
        layout.addWidget(editor)
        result = w.label("")
        layout.addWidget(result)
        layout.addWidget(
            w.label(
                "Сумма только по введённым данным. Размер рамки не используется. Журнал U остаётся без изменений."
            )
        )
        save = w.button("Сохранить измерения", dialog.accept)
        layout.addWidget(save)
        layout.addWidget(w.button("Отмена", dialog.reject))

        def recalc():
            try:
                values = sp.readings(editor.toPlainText())
                best = sp.maximum100(values)
                if best:
                    total, start, n = best
                    msg = (
                        f"Максимум ∑ = {total/1000:.3f} мм · {n} из {len(values)} пор\n"
                        f"От {start/1000:.3f} включительно до {start/1000+100:.3f} мм исключительно"
                    )
                    if len(set(map(tuple, values))) != len(values):
                        msg += (
                            "\nПовтор координаты и размера. Проверьте возможный дубль."
                        )
                    result.setText(msg)
                else:
                    result.setText(
                        "Нет данных. Сохранение пустого списка очистит измерения."
                    )
                save.setEnabled(True)
            except ValueError as exc:
                result.setText(str(exc))
                save.setEnabled(False)

        editor.textChanged.connect(recalc)
        recalc()
        if dialog.exec() != QDialog.Accepted or token != (w.file_token, w.frame_token):
            return
        values = sp.readings(editor.toPlainText())
        if (
            old
            and not values
            and QMessageBox.question(w, "∑", "Очистить список измерений этого файла?")
            != QMessageBox.Yes
        ):
            return
        if token != (w.file_token, w.frame_token):
            return
        try:
            dv.verify_source(w.path, w.stamp)
        except Exception as exc:
            w.error(exc)
            return
        w.record["pore_ledger_v1"] = values
        if not w.save_record():
            w.record["pore_ledger_v1"] = old
            w.mark_dirty()

    def start_manual(self):
        if not self.active or self.w.raw is None:
            return
        if self.v.picking == "manual":
            self.w.tool("pan")
            return
        self.w.tool("roi")
        self.v.picking = "manual"
        self.draw_token = self.w.frame_token
        self.add_box.setText("Отмена · ПКМ")
        self.v.setFocus()
        self.w.statusBar().showMessage("Обведите одну индикацию мышью. ПКМ — отмена.")

    def finish_manual(self, data):
        w = self.w
        w.tool("pan")
        token = self.draw_token
        if not self.active or w.raw is None or token != w.frame_token or w.space_held:
            return
        x, y, a, b = map(int, data)
        h, width = w.raw.shape
        if not (0 <= x < a <= width and 0 <= y < b <= h):
            return
        box = [x, y, a, b]
        key = "manual:" + ",".join(map(str, box))
        if key in self.records():
            self.sync_keep(key)
            return
        for other, entry in self.records().items():
            if entry["bbox"] == box:
                w.info_message(
                    "Для этих координат уже есть решение. Проверьте прежнюю метку."
                )
                return
        labels = [self.klass.itemText(i) for i in range(1, self.klass.count())]
        choice, ok = QInputDialog.getItem(
            w,
            "Подтвердить ручную метку",
            f"Экспозиция {w.index+1} · {a-x} × {b-y} px\nВыберите класс. OK сохранит подтверждённую область.",
            labels,
            0,
            False,
        )
        if not ok or not self.active or token != w.frame_token:
            return
        try:
            dv.verify_source(w.path, w.stamp)
        except Exception as exc:
            w.error(exc)
            return
        fr = w.current_record()
        prev = fr.get(KEY, {})
        entry = dict(
            mode="manual",
            bbox=box,
            class_code=self.klass.itemData(labels.index(choice) + 1),
            status="positive",
            updated=datetime.now(timezone.utc).isoformat(),
            version=VERSION,
        )
        fr[KEY] = {**prev, key: entry}
        if not w.save_record():
            fr[KEY] = prev
            w.mark_dirty()
        self.sync_keep(key)

    def update_counts(self):
        if not self.w.record:
            self.totals.clear()
            return
        frames, rows = manifest(self.w)
        s = review_counts(rows)
        classes = "   ".join(f"{k} × {v}" for k, v in sorted(s["classes"].items()))
        self.totals.setText(
            f"DCM   ·   С решениями {s['frames']} из {len(frames)}\n"
            f"Подтверждено {s['positive']}   ·   Вручную {s['manual']}\n"
            f"Отклонено подсказок {s['negative']}\n" + classes
        )

    def open(self, on):
        w = self.w
        self.active = on
        w.inspector.show()
        w.section.setVisible(not on)
        w.tabs.setVisible(not on)
        self.panel.setVisible(on)
        if on:
            w.edit_band.setChecked(False)
            w.tool("pan")
            self.previous = (
                w.weld_button.isChecked(),
                w.screen_mode.currentIndex(),
                w.sensitivity_mode.currentIndex(),
            )
            w.weld_button.setChecked(True)
            if not self.mode.currentIndex():
                self.mode.setCurrentIndex(1)
        else:
            w.cancel_pick()
            weld, mode, level = self.previous
            w.screen_mode.setCurrentIndex(mode)
            w.sensitivity_mode.setCurrentIndex(level)
            w.weld_button.setChecked(weld)
        self.sync()

    def records(self):
        return (self.w.current_record() or {}).get(KEY, {})

    def sync(self):
        w = self.w
        v = self.v
        keep = (
            self.items[self.idx][0]
            if self.idx >= 0 and self.token and self.token[0] == w.frame_token
            else None
        )
        self.idx = -1
        self.items = []
        self.token = None
        v.update()
        if not self.active:
            return
        mode = v.mark_kind
        self.group_only.setVisible(mode == 1)
        self.guard.setVisible(mode == 1)
        self.group_data = {}
        grouped = mode == 1 and self.group_only.isChecked()
        self.add_box.setEnabled(w.raw is not None)
        self.update_counts()
        if w.raw is not None and w.current_record() is not None:
            self.token = (w.frame_token, w.hint_key)
            h, b = w.raw.shape
            if grouped:
                for tag, group in v.pore_groups:
                    if len(group) < 3:
                        continue
                    box = [
                        min(x for x, y, a, b in group),
                        min(y for x, y, a, b in group),
                        max(x + a for x, y, a, b in group),
                        max(y + b for x, y, a, b in group),
                    ]
                    parts = sorted([x, y, x + a, y + b] for x, y, a, b in group)
                    key = "group:" + json.dumps(parts, separators=(",", ":"))
                    self.group_data[key] = dict(proposal=tag, members_xyxy=parts)
                    self.items.append((key, box))
            for x, y, dx, dy in (v.suggestions if mode and not grouped else ()):
                box = [
                    max(0, int(x)),
                    max(0, int(y)),
                    min(b, int(x + dx)),
                    min(h, int(y + dy)),
                ]
                key = FIELDS[mode] + ":" + ",".join(map(str, box))
                self.items.append((key, box))
            self.items.sort(
                key=lambda t: (
                    (t[1][1], t[1][0])
                    if v.weld_tracks and v.weld_tracks[0]
                    else (t[1][0], t[1][1])
                )
            )
            known = {k for k, _ in self.items}
            for k, entry in self.records().items():
                if k.startswith("group:") != grouped:
                    continue
                if entry["mode"] in ("manual", FIELDS[mode]) and k not in known:
                    self.items.append((k, entry["bbox"]))
        self.select(next((i for i, (k, _) in enumerate(self.items) if k == keep), 0))

    def status(self, key):
        return self.records().get(key, {}).get("status", "pending")

    def select(self, i):
        w = self.w
        n = len(self.items)
        self.idx = i % n if n else -1
        self.v.update()
        states = [self.status(k) for k, _ in self.items]
        yes = states.count("positive")
        no = states.count("negative")
        self.summary.setText(
            f'<b style="color:#50e5b3">✓ {yes}</b>&nbsp;&nbsp;&nbsp;<b style="color:#ff818b">× {no}</b>&nbsp;&nbsp;&nbsp;<span style="color:#ffbf69">Осталось {n-yes-no}</span>'
        )
        self.progress.setRange(0, max(n, 1))
        self.progress.setValue(yes + no)
        for b in (
            self.zoom,
            self.klass,
            self.prev,
            self.next,
            self.accept,
            self.reject,
        ):
            b.setEnabled(bool(n))
        self.skip.setEnabled(yes + no < n)
        self.clear.setText("Снять решение")
        self.clear.setEnabled(False)
        self.output.setEnabled(w.record is not None)
        self.klass.setCurrentIndex(0)
        if not n:
            self.counter.setText("Нет меток")
            self.coords.clear()
            msg = (
                "Откройте снимок"
                if w.raw is None
                else (
                    "Включите поиск"
                    if not self.mode.currentIndex()
                    else (
                        w.hint_label.text()
                        if self.v.weld_tracks
                        else w.weld_note.text()
                    )
                )
            )
            if self.v.mark_kind == 1 and self.group_only.isChecked():
                msg = "Нет групп. Снимите флажок для проверки точек."
            self.preview.setText(msg or "Нет подсказок в этой зоне")
            return
        k, box = self.items[self.idx]
        if k.startswith("manual:"):
            self.reject.setEnabled(False)
            self.clear.setText("Удалить рамку")
        st = self.status(k)
        self.clear.setEnabled(st != "pending")
        label = self.records().get(k, {}).get("class_code")
        if label:
            self.klass.setCurrentIndex(max(0, self.klass.findData(label)))
        self.counter.setText(
            f'<b>{self.idx+1} / {n}</b>&nbsp;&nbsp;&nbsp;<span style="color:{PALETTE[st]}">{STATUS[st]}</span>'
        )
        x, y, a, b = box
        cx = (x + a) // 2
        cy = (y + b) // 2
        half = max(28, (max(a - x, b - y) * 3) // 4)
        l = max(0, cx - half)
        t = max(0, cy - half)
        chip = w.raw[t : cy + half, l : cx + half]
        low, high = np.percentile(chip, [1, 99])
        img = dv.display8(
            dv.normalize_raw(
                chip, w.frames[w.index]["photo"], (float(low), float(high))
            )
        )
        if self.v.flip_v:
            img = np.flipud(img)
        if self.v.flip_h:
            img = np.fliplr(img)
        img = np.rot90(img, -int(self.v.rotation // 90))
        self.preview.setPixmap(
            QPixmap.fromImage(dv.qimage_gray(img)).scaled(
                208, 150, Qt.KeepAspectRatio, Qt.FastTransformation
            )
        )
        self.coords.setText(
            f"X {cx}   Y {cy}   ·   GV {float(w.raw[cy,cx]):g}   ·   автоокно"
        )

        if k.startswith("group:"):
            meta = self.group_data.get(k, self.records().get(k, {}))
            self.coords.setText(
                f"Группа · {meta.get('proposal','?')}? · {len(meta.get('members_xyxy',[]))} точек. Решение только о группе."
            )

    def focus(self):
        if self.idx < 0:
            return
        x, y, a, b = self.items[self.idx][1]
        v = self.v
        v.center_x = (x + a) / 2
        v.center_y = (y + b) / 2
        v.set_zoom(min(3.0, min(v.width(), v.height()) / (max(a - x, b - y) + 120)))

    def step(self, delta):
        self.select(self.idx + delta)
        self.ensure_visible()

    def ensure_visible(self):
        if self.idx < 0:
            return
        t = QTransform()
        self.v.apply_transform(t)
        if (
            not self.v.rect()
            .adjusted(20, 20, -20, -20)
            .contains(self.geometry(t, self.items[self.idx][1]).center().toPoint())
        ):
            self.focus()

    def pending(self):
        for d in range(1, len(self.items) + 1):
            i = (self.idx + d) % len(self.items)
            if self.status(self.items[i][0]) == "pending":
                self.select(i)
                self.ensure_visible()
                break

    def decide(self, status):
        w = self.w
        if (
            not self.active
            or self.idx < 0
            or self.token != (w.frame_token, w.hint_key)
            or w.raw is None
            or w.space_held
        ):
            return
        try:
            dv.verify_source(w.path, w.stamp)
        except Exception as e:
            w.error(e)
            return
        key, box = self.items[self.idx]
        fr = w.current_record()
        manual = key.startswith("manual:")
        if manual and (
            status == "negative"
            or (status == "positive" and not self.klass.currentData())
        ):
            return
        if (
            key.startswith("group:")
            and status == "positive"
            and self.klass.currentData() not in ("Ab", "Ac")
        ):
            w.info_message(
                "Выберите Ab или Ac. Чтобы проверить отдельные поры, отключите режим групп."
            )
            return
        prev = fr.get(KEY, {})
        rows = prev.copy()
        if status == "pending":
            rows.pop(key, None)
        else:
            rows[key] = dict(
                mode="manual" if manual else FIELDS[self.v.mark_kind],
                bbox=box,
                status=status,
                class_code=self.klass.currentData() if status == "positive" else None,
                updated=datetime.now(timezone.utc).isoformat(),
                version=VERSION,
            )
        if key.startswith("group:") and status != "pending":
            meta = self.group_data.get(key, prev.get(key, {}))
            rows[key].update(
                proposal=meta["proposal"],
                members_xyxy=meta["members_xyxy"],
                scope="group only, not a decision on individual pores",
            )
        fr[KEY] = rows
        if not w.save_record():
            fr[KEY] = prev
            w.mark_dirty()
        self.sync_keep(key)

    def sync_keep(self, key):
        self.sync()
        for i, (k, _) in enumerate(self.items):
            if k == key:
                self.select(i)
                break

    def geometry(self, t, box):
        x, y, a, b = box
        return t.mapRect(QRectF(x, y, a - x, b - y))

    def paint(self, p, t):
        if self.v.weld_hidden:
            return
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing)
        self.v.draw_groups(p, t)
        for i, (k, box) in enumerate(self.items):
            r = self.geometry(t, box)
            pt = r.center()
            s = self.status(k)
            color = PALETTE[s]
            radius = max(7.0, max(r.width(), r.height()) * 0.5 + 3)
            for ink, width in [("#101721", 3.6), (color, 1.8)]:
                p.setPen(QPen(QColor(ink), width))
                if self.v.mark_kind == 1 and not k.startswith(("manual:", "group:")):
                    p.drawEllipse(pt, radius, radius)
                else:
                    p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), 3, 3)
            if s != "pending":
                p.setPen(QPen(QColor(color), 2))
                if s == "positive":
                    p.drawLine(pt + QPointF(-4, 0), pt + QPointF(-1, 3))
                    p.drawLine(pt + QPointF(-1, 3), pt + QPointF(5, -4))
                else:
                    for sign in (-1, 1):
                        p.drawLine(
                            pt + QPointF(-3, 3 * sign), pt + QPointF(3, -3 * sign)
                        )
            if i == self.idx:
                p.setPen(QPen(QColor("#ffffff"), 1.4))
                p.drawRoundedRect(r.adjusted(-8, -8, 8, 8), 5, 5)
                if self.v.zoom < 1.4:
                    continue
                rect = QRectF(pt.x() - 17, r.top() - 35, 34, 21)
                p.fillRect(rect, QColor("#ecf3fa"))
                p.setPen(QColor("#102032"))
                p.drawText(rect, Qt.AlignCenter, f"{i+1:02d}")
        p.restore()

    def click(self, event):
        v = self.v
        if (
            not self.active
            or v.tool != "pan"
            or v.weld_hidden
            or v.picking
            or v.editing
            or event.button() not in (Qt.LeftButton, Qt.RightButton)
        ):
            return False
        t = QTransform()
        v.apply_transform(t)
        pt = event.position()
        hits = []
        for i, (_, box) in enumerate(self.items):
            r = self.geometry(t, box)
            dist = (pt - r.center()).manhattanLength()
            if r.adjusted(-7, -7, 7, 7).contains(pt) or dist < 13:
                hits.append((dist, i))
        if not hits:
            return False
        if min(hits)[1] != self.idx:
            self.select(min(hits)[1])
        v.setFocus()
        event.accept()
        if event.button() == Qt.RightButton:
            token = self.token
            item = self.items[self.idx]
            menu = QMenu(v)
            actions = {
                menu.addAction(title): s
                for title, s in (
                    [("Обновить класс", "positive"), ("Удалить рамку", "pending")]
                    if item[0].startswith("manual:")
                    else [
                        ("✓   Подтвердить", "positive"),
                        ("×   Отклонить подсказку", "negative"),
                        ("Снять решение", "pending"),
                    ]
                )
            }
            choice = menu.exec(event.globalPosition().toPoint())
            menu.deleteLater()
            if (
                choice in actions
                and self.token == token
                and self.idx >= 0
                and self.items[self.idx] == item
            ):
                self.decide(actions[choice])
        return True

    def export(self):
        w = self.w
        if not w.record or not w.save_record():
            return
        frames, rows = manifest(w)
        if not rows and not any(
            "manual_gap" in f or "file_pore_ledger" in f for f in frames
        ):
            w.info_message("В файле нет проверенных меток.")
            return
        dest, _ = QFileDialog.getSaveFileName(
            w,
            "Новый файл разметки",
            str(Path.home() / (w.path.stem + "_reviews.json")),
            "JSON (*.json)",
        )
        if not dest:
            return
        w.submit(
            export_file,
            (dest, w.path, w.stamp, frames, rows),
            lambda n: w.info_message(
                f"Решений: {n}. Замеров H: {sum(1 for f in frames if 'manual_gap' in f)}. Снимки в JSON не входят."
            ),
            w.error,
            background=True,
        )


def display_pitch(frame, scale):
    """Row and column pitch in raw coordinates. Never assign detector pitch to scale."""
    if scale > 0 and math.isfinite(scale):
        return scale, scale, "Объект"
    for field in ("spacing", "detector"):
        pair = frame.get(field)
        if isinstance(pair, (list, tuple)) and len(pair)==2:
            try:
                y,x = map(float,pair)
                if 0 < x <= 100 and 0 < y <= 100:
                    return y,x,"DCM"
            except (TypeError, ValueError, OverflowError):
                pass
    return 1,1,"px"


def length_label(pitch, dx, dy):
    sy,sx,source = pitch
    length = math.hypot(dx*sx,dy*sy)
    if source=="px":
        text = f"{length:.2f} px"
    else:
        text = ("≈ " if source=="DCM" else "") + f"{length:.2f} мм"
    return text.replace(".",",")


def box_labels(pitch, box, rotation=0):
    x,y,a,b = box
    labels = (length_label(pitch,a-x,0),length_label(pitch,0,b-y))
    return labels[::-1] if rotation%180 else labels


class DimensionOverlay:
    pitch = (1,1,"px")
    measure_boxes = ()
    label_hits = ()

    def hit_line(self, point):
        for i,poly in self.label_hits:
            if self.show_measurements and i<len(self.lines) and poly.containsPoint(
                    QPointF(point),Qt.FillRule.OddEvenFill):
                return i
        visible = self.show_measurements
        self.show_measurements = False
        try:
            return super().hit_line(point)
        finally:
            self.show_measurements = visible

    def dimension_paint(self):
        self.label_hits = []
        if self.image is None or self.weld_hidden:
            return
        boxes = list(self.measure_boxes)
        lines = list(self.lines)
        if self.start is not None and self.hover is not None:
            pt = self.map_raw(self.hover)
            if self.inside(pt):
                coords = [self.start.x(),self.start.y(),pt.x(),pt.y()]
                if self.tool=="line":
                    lines.append(coords)
                elif self.tool=="measure":
                    boxes.append(coords)
        if not boxes and not lines:
            return
        t = QTransform()
        self.apply_transform(t)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            f = p.font()
            f.setPixelSize(15)
            f.setBold(True)
            p.setFont(f)
            ink = QColor("#ffba37")
            area = QRectF(self.rect()).adjusted(3,3,-3,-3)
            def tag(text, center, degrees, idx=None):
                if not self.show_measurements:
                    return
                p.save()
                width = p.fontMetrics().horizontalAdvance(text)+12
                rect = QRectF(-width/2,-12,width,24)
                tr = QTransform()
                tr.translate(center.x(),center.y())
                tr.rotate(degrees)
                bounds = tr.mapRect(rect)
                dx = max(area.left()-bounds.left(), min(0.,area.right()-bounds.right()))
                dy = max(area.top()-bounds.top(), min(0.,area.bottom()-bounds.bottom()))
                p.translate(center.x()+dx,center.y()+dy)
                p.rotate(degrees)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(5,16,29,216))
                p.drawRoundedRect(rect,4,4)
                p.setPen(QColor("#81deff"))
                p.drawText(rect,CENTER,text)
                if idx is not None:
                    self.label_hits.append((idx,p.worldTransform().map(QPolygonF(rect))))
                p.restore()

            for idx,(x,y,a,b) in enumerate(lines):
                u,v = t.map(QPointF(x,y)),t.map(QPointF(a,b))
                if not QRectF(u,v).normalized().adjusted(-2,-2,2,2).intersects(area):
                    continue
                dx,dy = v.x()-u.x(),v.y()-u.y()
                angle = (math.degrees(math.atan2(dy,dx))+90)%180-90
                rad = math.radians(angle)
                norm = QPointF(-math.sin(rad),math.cos(rad))
                p.setPen(QPen(ink,1.8))
                p.drawLine(u,v)
                for end in (u,v):
                    p.drawLine(end-norm*6,end+norm*6)
                mid = (u+v)*.5
                tag(length_label(self.pitch,a-x,b-y),mid+norm*21,angle,idx)
            for box in boxes:
                x,y,a,b = box
                frame = t.mapRect(QRectF(QPointF(x,y),QPointF(a,b)).normalized())
                if not frame.intersects(area):
                    continue
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(ink,1.6))
                p.drawRect(frame)
                p.setBrush(QColor("#142031"))
                for pt in (frame.topLeft(),frame.topRight(),frame.bottomLeft(),frame.bottomRight()):
                    p.drawEllipse(pt,2.4,2.4)
                horizontal,vertical = box_labels(self.pitch,box,self.rotation)
                cx,cy = frame.center().x(),frame.center().y()
                top = frame.top()-18 if frame.top()>34 else frame.bottom()+18
                left = frame.left()-18 if frame.left()>34 else frame.right()+18
                hw = p.fontMetrics().horizontalAdvance(horizontal)/2+6
                if frame.width()<2*hw:
                    cx = frame.left()+hw if left<frame.left() else frame.right()-hw
                tag(horizontal,QPointF(cx,top),0)
                tag(vertical,QPointF(left,cy),-90)
            if self.show_measurements and self.pitch[2]=="DCM":
                text = "≈ по DCM  ·  масштаб объекта не задан"
                tag(text,QPointF(p.fontMetrics().horizontalAdvance(text)/2+20,20),0)
        finally:
            p.end()


class GVCanvas(DimensionOverlay, WeldTools.Editable, cards.LineCanvas):
    regions = None
    marker = None
    picking = None
    cancelled = Signal()
    snr_rect = None
    placed = Signal(int, int)
    weld_tracks = None
    weld_width = 1.0
    weld_hidden = False

    split_enabled = False
    split_fraction = 0.5
    split_reference = None
    split_drag = False
    split_cache = None

    def clear(self):
        self.measure_boxes = ()
        self.label_hits = ()
        self.split_drag = False
        self.split_cache = None
        super().clear()

    def split_x(self):
        return round(self.width() * self.split_fraction)

    def has_split(self):
        ref = self.split_reference
        return (
            self.split_enabled
            and not self.weld_hidden
            and self.image is not None
            and ref is not None
            and ref.image is not None
            and ref.image.size() == self.image.size()
        )

    def draw_reference(self, painter, target):
        if not self.has_split():
            return
        ref = self.split_reference
        img = ref.image
        if self.zoom < 0.98:
            size = self.scaled_size
            key = (img.cacheKey(), size)
            if self.split_cache is None or self.split_cache[0] != key:
                small = cv2.resize(ref.array, size, interpolation=cv2.INTER_AREA)
                self.split_cache = (key, dv.qimage_gray(small))
            img = self.split_cache[1]
        painter.save()
        transform = painter.worldTransform()
        painter.resetTransform()
        painter.setClipRect(0, 0, self.split_x(), self.height())
        painter.setWorldTransform(transform)
        painter.drawImage(target, img)
        painter.restore()

    def draw_divider(self):
        if not self.has_split():
            return
        p = QPainter(self)
        try:
            x = self.split_x()
            p.setPen(QPen(QColor("#55e6d1"), 2))
            p.drawLine(x, 0, x, self.height())
            p.fillRect(x - 16, 8, 32, 25, QColor("#12554f"))
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(x - 16, 8, 32, 25), CENTER, "↔")
            for start, label in ((x - 115, "Исходное"), (x + 18, "Обработка")):
                if 0 <= start <= self.width() - 97:
                    box = QRectF(start, 8, 97, 25)
                    p.fillRect(box, QColor(9, 20, 29, 220))
                    p.drawText(box, CENTER, label)
        finally:
            p.end()

    def mouseMoveEvent(self, event):
        if self.split_drag:
            self.split_fraction = min(
                0.98, max(0.02, event.position().x() / max(1, self.width()))
            )
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.split_drag and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            self.split_drag = False
            event.accept()
            return
        if (self.tool=="measure" and self.start is not None and self.image is not None
                and event.button()==Qt.MouseButton.LeftButton):
            start,end = self.start,self.map_raw(event.position())
            self.start = None
            self.dragging = False
            if self.inside(end):
                x,a = sorted((start.x(),end.x()))
                y,b = sorted((start.y(),end.y()))
                if min(a-x,b-y)*self.zoom>=1:
                    self.selection.emit("measure",[x,y,a,b])
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def draw_weld(self, p, t):
        if not self.weld_tracks or self.weld_hidden:
            return
        vertical, tracks = self.weld_tracks
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setClipRect(t.mapRect(QRectF(0, 0, self.image.width(), self.image.height())))
        for u, v, r in tracks:
            direction = t.map(QPointF(1, 0) if vertical else QPointF(0, 1)) - t.map(
                QPointF(0, 0)
            )
            order = 1 if direction.x() + direction.y() >= 0 else -1
            for sign, ink in ((-order, "#55f1d0"), (order, "#ffc565")):
                path = QPainterPath()
                end = self.image.width() if vertical else self.image.height()
                edge = np.clip(v + sign * r * self.weld_width, 0, end - 1)
                for i, (x, y) in enumerate(zip(u, edge)):
                    pt = t.map(QPointF(y, x) if vertical else QPointF(x, y))
                    if i:
                        path.lineTo(pt)
                    else:
                        path.moveTo(pt)
                for color, size in (("#13232d", 3.1), (ink, 1.55)):
                    pen = QPen(QColor(color), size)
                    if getattr(self, "band_uncertain", False):
                        pen.setDashPattern([9 / size, 5 / size])
                    p.setPen(pen)
                    p.drawPath(path)
        p.restore()

    def mousePressEvent(self, event):
        if (
            self.has_split()
            and event.button() == Qt.MouseButton.LeftButton
            and abs(event.position().x() - self.split_x())
            <= (16 if event.position().y() < 34 else 6)
            and self.start is None
        ):
            self.split_drag = True
            event.accept()
            return
        if getattr(self, "review", None) and self.review.click(event):
            return
        if self.grab_band(event):
            return
        if self.picking and event.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()
            event.accept()
            return
        if self.picking == "SNR" and event.button() == Qt.MouseButton.LeftButton:
            pt = self.map_raw(event.position())
            if self.inside(pt):
                self.placed.emit(int(pt.x()), int(pt.y()))
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        labels = self.show_measurements
        self.show_measurements = False
        try:
            super().paintEvent(event)
        finally:
            self.show_measurements = labels
        self.draw_divider()
        self.dimension_paint()
        if self.image is None or not (
            self.weld_tracks
            or (getattr(self, "review", None) and self.review.active)
            or self.regions
            or self.marker
            or self.snr_rect
        ):
            return
        p = QPainter(self)
        try:
            t = QTransform()
            self.apply_transform(t)
            self.draw_weld(p, t)
            if getattr(self, "review", None) and self.review.active:
                self.review.paint(p, t)
            else:
                self.extras(p, t)
            for name, color in zip(("A", "B"), COLORS):
                rect = (self.regions or {}).get(name)
                if not rect:
                    continue
                x, y, a, b = rect
                box = t.mapRect(QRectF(x, y, a - x, b - y))
                p.setPen(QPen(QColor(color), 1.6))
                p.drawRect(box)
                positions = [
                    QRectF(box.left(), box.top() - 21, 20, 20),
                    QRectF(box.right() + 1, box.bottom() + 1, 20, 20),
                    QRectF(box.left() - 21, box.bottom() + 1, 20, 20),
                    QRectF(box.right() + 1, box.top() - 21, 20, 20),
                ]
                tag = next(
                    (
                        r
                        for r in positions
                        if QRectF(self.rect()).contains(r)
                        and self.hit_line(r.center()) is None
                    ),
                    positions[0],
                )
                p.fillRect(tag, QColor(color))
                p.setPen(QColor("#09131a"))
                p.drawText(tag, CENTER, name)
            if self.snr_rect:
                x, y, width, height, value = self.snr_rect
                box = t.mapRect(QRectF(x, y, width, height))
                p.setPen(QPen(QColor("#ffbc57"), 1.5))
                p.drawRect(box)
                label = "SNR GV  " + number(value)
                size = p.fontMetrics().horizontalAdvance(label) + 16
                tag = QRectF(
                    max(0, min(self.width() - size, box.left())),
                    box.bottom() + 5,
                    size,
                    24,
                )
                if tag.bottom() > self.height():
                    tag.moveBottom(box.top() - 5)
                p.fillRect(tag, QColor(11, 17, 25, 230))
                p.drawText(tag, CENTER, label)
            if self.marker:
                x, y = self.marker
                pt = t.map(QPointF(x + 0.5, y + 0.5))
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                for col, width in (("#10151b", 4), ("#ffe082", 2)):
                    p.setPen(QPen(QColor(col), width))
                    p.drawEllipse(pt, 6.0, 6.0)
        finally:
            p.end()


dv.ImageCanvas = GVCanvas


class Graph(QWidget):
    bounds = None
    hover = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 112)
        self.setMouseTracking(True)
        self.data = None
        self.scale = 0
        self.pos = -1
        self.curve = None

    def assign(self, data, scale):
        self.data = data
        self.scale = scale
        self.pos = -1
        self.curve = None
        self.update()

    def box(self):
        return QRectF(75, 14, self.width() - 101, self.height() - 44)

    def resizeEvent(self, event):
        self.curve = None
        super().resizeEvent(event)

    def mouseMoveEvent(self, event):
        if self.data is None:
            return
        box = self.box()
        t = (event.position().x() - box.left()) / box.width()
        self.pos = round(max(0, min(1, t)) * (len(self.data[0]) - 1))
        self.hover.emit(self.pos)
        self.update()

    def leaveEvent(self, event):
        self.pos = -1
        self.hover.emit(-1)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor("#0b1119"))
            p.setPen(QColor("#a3b5ca"))
            if self.data is None:
                p.drawText(
                    self.rect(), CENTER, "Проведите линию на снимке двумя щелчками"
                )
                return
            d, x, y, g = self.data
            box = self.box()
            lo, hi = self.bounds or (float(g.min()), float(g.max()))
            if lo == hi:
                lo -= 0.5
                hi += 0.5
            px = lambda i: box.left() + box.width() * i / (len(g) - 1)
            py = lambda v: box.bottom() - box.height() * (v - lo) / (hi - lo)
            for i in range(3):
                value = lo + (hi - lo) * i / 2
                yy = py(value)
                p.setPen(QColor("#2b3848"))
                p.drawLine(QPointF(box.left(), yy), QPointF(box.right(), yy))
                p.setPen(QColor("#acc0d2"))
                p.drawText(
                    QRectF(0, yy - 10, 69, 20),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{value:.6g}".replace(".", ","),
                )
            length = d[-1] * (self.scale or 1)
            for i in range(5 if box.width() > 480 else 3):
                t = i / (4 if box.width() > 480 else 2)
                xx = box.left() + t * box.width()
                left = min(xx - 46, self.width() - 94)
                p.drawText(
                    QRectF(left, box.bottom() + 3, 92, 23),
                    CENTER,
                    number(length * t) + (" мм" if self.scale else " px"),
                )
            if self.curve is None:
                self.curve = QPainterPath(QPointF(px(0), py(g[0])))
                # Preserve local extrema when many samples share one screen column.
                stride = max(1, int(len(g) / box.width()))
                for i in range(0, len(g), stride):
                    group = g[i : i + stride]
                    for j in sorted({i + int(group.argmin()), i + int(group.argmax())}):
                        self.curve.lineTo(px(j), py(g[j]))
                self.curve.lineTo(px(len(g) - 1), py(g[-1]))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor(COLORS[0]), 1.4))
            p.drawPath(self.curve)
            if self.pos >= 0:
                xx = px(self.pos)
                p.setPen(QPen(QColor("#ffcf76"), 1.3))
                p.drawLine(QPointF(xx, box.top()), QPointF(xx, box.bottom()))
                p.setBrush(QColor("#ffcf76"))
                p.drawEllipse(QPointF(xx, py(g[self.pos])), 4.0, 4.0)
        finally:
            p.end()


COMPACT_STYLE = """
QWidget {background:#121820;color:#d4deea;font-family:"Segoe UI","DejaVu Sans";font-size:12px}
QLabel {background:transparent}
QLabel#caption {font-size:11px;color:#90a4bb;font-weight:600; padding:4px}
QPushButton {background:#202a37;border:1px solid #2c3949;border-radius:6px;padding:5px 8px;min-height:18px}
QPushButton::menu-indicator {subcontrol-position:right center;right:4px}
QPushButton:has-menu {padding-right:17px}
QPushButton:hover, QComboBox:hover {background:#2b3848;border:1px solid #53677d}
QPushButton#primary {background:#bb3946;border:1px solid #d34b57;font-weight:600;color:white}
QPushButton#primary:hover {background:#d74954}
QPushButton:checked, QPushButton[active="true"] {background:#143e42;border:1px solid #297674;color:#80ebdb}
QPushButton:disabled {background:#171f28;color:#6b8095;border-color:#26303c}
QMenu {background:#1b2430;border:1px solid #39475a;padding:5px}
QMenu::item {padding:8px 26px;border-radius:4px}
QMenu::item:selected {background:#314354}
QMenu::separator {height:1px;background:#374658;margin:4px}
QComboBox, QSpinBox,QDoubleSpinBox,QLineEdit {background:#10151d;border:1px solid #334153;padding:5px;border-radius:5px}
QComboBox#section {background:#243143;color:#f2f6fa;font-size:14px;font-weight:600;padding:8px}
QComboBox QAbstractItemView {selection-background-color:#2b565e}
QListWidget {background:#0d1219;border:1px solid #232e3b;border-radius:7px;padding:3px}
QListWidget::item {padding:6px 4px;border-radius:4px}
QListWidget::item:selected {background:#233e49;color:#e2fffa;border-left:3px solid #46c2b5}
QListWidget::item:hover {background:#283849}
QSlider::groove:horizontal {background:#344150;height:4px}
QSlider::sub-page:horizontal {background:#4fb9b1}
QSlider::handle:horizontal {background:#e5f1f3;border-radius:6px;width:12px;margin:-4px 0}
QCheckBox::indicator:checked {background:#238a83;border:1px solid #72dfce}
QSplitter::handle {background:#202a36}
QTabWidget::pane {border:none}
QStatusBar {background:#10151c;color:#8da2b8}
"""


class RedUsersLab153(WeldTools.Workbench, cards.RedUsersLab152):
    def export_pdf(self):
        import MacroRK

        try:
            row = self.get_current_journal_link()
            MacroRK.show(self, row)
        except Exception as exc:
            self.error(
                str(exc)
                + "\nДля запуска без связи выберите строку в Архиве РК → Макрос РК."
            )

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "RedUsersLab 1.5.7.1 · PRO · Industrial Digital Radiography"
        )
        self.gv_dock = QDockWidget("Профиль GV   /   Исходные пиксели", self)
        self.gv_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.gv_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.gv_dock)
        panel = QWidget()
        self.gv_dock.setWidget(panel)
        root = QHBoxLayout(panel)
        root.setContentsMargins(8, 3, 8, 4)
        left = QVBoxLayout()
        root.addLayout(left, 1)
        row = QHBoxLayout()
        left.addLayout(row)
        self.selector = QComboBox()
        self.selector.setMinimumWidth(114)
        self.selector.currentIndexChanged.connect(self.refresh_profile)
        self.new_line = self.button("Новая линия", lambda: self.tool("line"))
        self.csv_button = self.button("CSV", self.save_profile_csv)
        self.copy_button = self.button("Копировать", self.copy_samples)
        self.copy_button.setToolTip("Копировать профиль в Excel через буфер обмена")
        self.axis = QComboBox()
        self.axis.addItems(["Y · профиль", "Y · весь кадр", "Y · от нуля"])
        self.axis.currentIndexChanged.connect(self.refresh_profile)
        self.band = QComboBox()
        self.band.addItems([f"Полоса {n} px" for n in WIDTHS])
        self.band.setToolTip(
            "Среднее поперёк линии. За границей кадра отсчёты пропускаются."
        )
        self.band.currentIndexChanged.connect(self.refresh_profile)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        for obj in [
            self.selector,
            self.new_line,
            self.csv_button,
            self.copy_button,
            self.axis,
            self.band,
            self.summary,
        ]:
            row.addWidget(obj)
        row.setStretch(6, 1)
        self.graph = Graph()
        self.graph.setToolTip(
            "Значения исходных пикселей вдоль линии, без интерполяции. Равномерный шаг ≤ 1 px, один пиксель может встретиться повторно."
        )
        left.addWidget(self.graph, 1)
        self.readout = QLabel()
        self.readout.setStyleSheet("color:#e3ba72")
        left.addWidget(self.readout)
        self.graph.hover.connect(self.inspect_sample)
        self.side = QTabWidget()
        self.side.setMinimumWidth(370)
        self.side.setMaximumWidth(440)
        root.addWidget(self.side)
        contrast_page = QWidget()
        self.side.addTab(contrast_page, "Контраст A / B")
        layout = QVBoxLayout(contrast_page)
        self.a_button = self.button("A · Объект", lambda: self.pick("A"))
        self.b_button = self.button("B · Фон", lambda: self.pick("B"))
        self.clear_button = self.button("Сброс A/B", self.clear_regions)
        self.row(layout, self.a_button, self.b_button, self.clear_button)
        self.stats_labels = {}
        for name, color in zip(("A", "B"), COLORS):
            label = QLabel()
            label.setStyleSheet("color:" + color)
            self.stats_labels[name] = label
            layout.addWidget(label)
        self.result = self.label()
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setStyleSheet("background:#202d39;padding:6px;font-weight:bold")
        layout.addWidget(self.result)
        layout.addWidget(
            self.label(
                "Контраст = |ΔGV| / |среднее B| × 100 %. CNR = |ΔGV| / σ фона B. Используются все пиксели B. Без нормирования."
            )
        )
        layout.addStretch()
        filters = QWidget()
        self.side.addTab(filters, "Изображение")
        fl = QVBoxLayout(filters)
        self.filter_mode = QComboBox()
        self.filter_mode.addItems(FILTERS)
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(60)
        self.amount = QLabel("40 %")
        fl.addWidget(self.filter_mode)
        self.row(fl, QLabel("Сила"), self.strength, self.amount)
        self.reset_filter = self.button(
            "Отключить усиление", lambda: self.filter_mode.setCurrentIndex(0)
        )
        self.row(fl, self.reset_filter, self.button("Сравнение", self.toggle_compare))
        fl.addWidget(
            self.label(
                "Режимы шва используют исходные GV. Возможны ореолы и усиление шума. Сверяйте с оригиналом, удерживая пробел на снимке."
            )
        )
        fl.addStretch()
        self.snr_page = QWidget()
        self.side.addTab(self.snr_page, "SNR")
        options = QVBoxLayout(self.snr_page)
        self.size_box = QComboBox()
        self.size_box.addItems([f"{w} × {h} px" for w, h in SIZES])
        self.choose_snr = self.button("Указать центр", self.start_snr)
        self.row(
            options,
            self.size_box,
            self.choose_snr,
            self.button("Сброс", self.clear_snr),
        )
        self.sx = QSpinBox()
        self.sy = QSpinBox()
        self.row(
            options,
            QLabel("X₀"),
            self.sx,
            QLabel("Y₀"),
            self.sy,
            self.button("Замер", self.measure),
        )
        self.snr_info = self.label()
        self.snr_info.setStyleSheet("background:#202d39;color:#ffcf76;padding:5px")
        options.addWidget(self.snr_info)
        options.addWidget(
            self.label(
                "X₀, Y₀ — левый верхний пиксель в исходном кадре, от 0. GV без линеаризации. Не для нормативной оценки."
            )
        )
        options.addStretch()
        self.view.placed.connect(self.place_snr)
        self.size_box.currentIndexChanged.connect(self.size_changed)
        for spin in (self.sx, self.sy):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.measure)
        self.side.currentChanged.connect(self.sync_snr)
        self.filter_mode.currentIndexChanged.connect(self.filter_changed)
        self.strength.valueChanged.connect(self.filter_changed)
        self.gv_button = QPushButton("Профиль GV  ·  Ctrl+G")
        self.gv_button.setCheckable(True)
        self.gv_button.setStyleSheet(
            "QPushButton:checked{background:#155955;border-color:#44d7c6}"
        )
        self.centralWidget().layout().itemAt(0).layout().insertWidget(4, self.gv_button)
        self.gv_button.clicked.connect(
            lambda: self.gv_dock.setVisible(self.gv_button.isChecked())
        )
        shortcut = QShortcut(QKeySequence("Ctrl+G"), self)
        shortcut.activated.connect(self.gv_button.click)
        self.shortcuts.append(shortcut)
        self.view.cancelled.connect(lambda: self.tool("pan"))
        self.side.currentChanged.connect(lambda: self.cancel_pick())
        self.gv_dock.visibilityChanged.connect(self.visibility)
        self.gv_dock.hide()
        self.sync_gv()

        self.compact_ui()
        self.gap_label = self.label()
        self.gap_button = self.button("H · Последняя линия", self.gap_measure)
        self.gap_reset = self.button("Сброс H", self.gap_clear)
        area = self.tabs.widget(1).widget().layout()
        group = QVBoxLayout()
        group.addWidget(QLabel("ТЕПЛОВОЙ ЗАЗОР"))
        self.row(group, self.gap_button, self.gap_reset)
        group.addWidget(self.gap_label)
        area.insertLayout(0, group)
        self.gap_sync()
        hot = QShortcut(QKeySequence("Ctrl+Alt+V"), self)
        hot.activated.connect(self.vision_preset)
        self.shortcuts.append(hot)

    def compact_ui(self):
        from PySide6.QtWidgets import QMenu
        from PySide6.QtGui import QIcon, QPixmap
        from PySide6.QtSvg import QSvgRenderer

        def icon(path, color="#c6d5e5"):
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}" stroke="{color}" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
            pix = QPixmap(36, 36)
            pix.fill(Qt.GlobalColor.transparent)
            with QPainter(pix) as painter:
                QSvgRenderer(svg.encode()).render(painter)
            pix.setDevicePixelRatio(2)
            return QIcon(pix)

        def group(title, entries):
            btn = QPushButton(title)
            menu = QMenu(btn)
            btn.setMenu(menu)
            for name, fn in entries:
                if not name:
                    menu.addSeparator()
                else:
                    menu.addAction(name).triggered.connect(
                        lambda checked=False, f=fn: f()
                    )
            return btn

        def take(layout):
            widgets = []
            while layout.count():
                obj = layout.takeAt(0).widget()
                if obj is not None:
                    obj.hide()
                    widgets.append(obj)
            return widgets

        def add(layout, *widgets):
            for widget in widgets:
                layout.addWidget(widget)
                widget.show()

        self.setStyleSheet(COMPACT_STYLE)
        main = self.centralWidget().layout()
        head = main.itemAt(0).layout()
        bar = main.takeAt(1).layout()
        buttons = take(bar)
        logo = take(head)[0]
        logo.setText(
            '<span style="font-size:19px;font-weight:700;color:#f4f6fb">Red<span style="color:#ff6268">Users</span>Lab</span> &nbsp; <span style="color:#93a5ba">1.5.7.1 PRO</span>'
        )
        head.setSpacing(6)
        head.setContentsMargins(5, 3, 5, 5)
        opening = group(
            "Открыть",
            [
                ("Файлы DCM    Ctrl+O", self.open_files),
                ("Папки DCM и подпапки", self.open_folder),
                ("", None),
                ("Запустить автоимпорт", self.start_watch),
                ("Остановить автоимпорт", self.stop_watch),
            ],
        )
        opening.setObjectName("primary")
        opening.setIcon(icon("M2 19V5h7l3 3h9v3M2 19h17l3-8H5z", "#ffffff"))
        archive_btn = buttons[0]
        archive_btn.setIcon(icon("M3 4h18v5H3z M5 9v11h14V9 M10 13h4"))
        self.cards_button.setText("Карточки")
        self.cards_button.setIcon(icon("M4 5h16v15H4z M8 10h8M8 15h5"))
        self.gv_button.setText("Профиль GV")
        self.gv_button.setIcon(icon("M2 12h5l3-8 4 16 3-8h5", "#5de0cc"))
        for b, key in [
            (archive_btn, "Ctrl+J"),
            (self.cards_button, "Ctrl+K"),
            (self.gv_button, "Ctrl+G"),
        ]:
            b.setStyleSheet("")
            b.setToolTip(key)
        view = group(
            "Вид",
            [
                ("Вписать    F4", self.fit_view),
                ("Масштаб 1:1", lambda: self.view.set_zoom(1)),
                ("Лента экспозиций", self.toggle_strip),
                ("Сравнение с оригиналом", self.toggle_compare),
                ("", None),
                ("Боковые панели    Tab", self.toggle_panels),
                ("Полный экран    F11", self.fullscreen),
            ],
        )
        vm = view.menu()
        for name, obj in [
            ("Сохранять масштаб", self.keep_view),
            ("Плавное увеличение", self.smooth),
            ("Лупа    L", self.lens),
        ]:
            obj.hide()
            action = vm.addAction(name)
            action.setCheckable(True)
            action.setChecked(obj.isChecked())
            action.toggled.connect(obj.setChecked)
            obj.toggled.connect(action.setChecked)
        zoom = vm.addMenu("Увеличение лупы")
        for factor in ("2", "4", "8", "16"):
            zoom.addAction(factor + "×").triggered.connect(
                lambda checked=False, f=factor: self.lens_factor.setCurrentText(f)
            )
        more = group(
            "Ещё",
            [
                ("Анализ контраста    F3", self.analyze),
                ("Диагностика    Ctrl+D", self.export_diagnostic),
                ("", None),
                ("Сохранить карточку    Ctrl+S", self.save_record),
                ("Макрос РК    Ctrl+P", self.export_pdf),
                ("Отчёт по измерениям", super().export_pdf),
            ],
        )
        logo.setToolTip("RedUsersLab · by Алексей Ефесов")
        add(head, logo)
        head.addSpacing(15)
        add(head, opening, archive_btn, self.cards_button, self.gv_button)
        head.addStretch()
        credit = QLabel("© Алексей Ефесов")
        credit.setStyleSheet("color:#9baec3;font-size:12px;padding-right:10px")
        add(head, credit, view, more)
        left = self.left_panel.layout()
        left.setSpacing(6)
        left.itemAt(0).widget().setText("СНИМКИ")
        for j in (0, 2):
            left.itemAt(j).widget().setObjectName("caption")
        left.setStretch(1, 1)
        left.setStretch(3, 4)
        self.files.setMinimumHeight(43)
        self.watch_status.setWordWrap(True)
        self.watch_status.setStyleSheet("color:#8294a9;font-size:11px")
        left.addWidget(self.watch_status)
        self.watch_status.show()
        self.source_info.hide()
        details = QPushButton("Параметры снимка")
        details.clicked.connect(
            lambda: self.info_message(self.source_info.text() or "Откройте снимок")
        )
        left.insertWidget(left.indexOf(self.source_info), details)
        nav = left.itemAt(4).layout()
        for j, path in enumerate(("M15 5l-7 7 7 7", "M9 5l7 7-7 7")):
            b = nav.itemAt(j).widget()
            b.setIcon(icon(path))
            b.setText("")
            b.setFixedWidth(33)
            b.setToolTip(("Предыдущая", "Следующая")[j] + " экспозиция")
        nav.itemAt(2).widget().setText("К непросмотр.")
        center = self.compare_splitter.parentWidget().layout()
        tools = center.itemAt(3).layout()
        old = take(tools)
        take(center.takeAt(4).layout())
        self.pointer_buttons = dict(zip(("pan", "line", "roi", "annotation"), old[:4]))
        for btn, path in zip(
            old[:4],
            (
                "M12 2v20M2 12h20M9 5l3-3 3 3M5 9l-3 3 3 3M19 9l3 3-3 3M9 19l3 3 3-3",
                "M3 16L16 3l5 5L8 21z M7 12l3 3M11 8l2 2M15 4l3 3",
                "M3 9V4h5M16 4h5v5M3 15v5h5M16 20h5v-5",
                "M3 4h12l6 6-11 11-7-7zM8 9h1",
            ),
        ):
            btn.setIcon(icon(path))
        old[0].setText("Рука")
        old[2].setText("Область")
        old[2].setToolTip("Выделить область для статистики и анализа")
        orientation = group(
            "Поворот",
            [
                ("Влево на 90°", lambda: self.rotate(-90)),
                ("Вправо на 90°", lambda: self.rotate(90)),
                ("Отразить по вертикали", lambda: self.flip("flip_v")),
                ("Отразить по горизонтали", lambda: self.flip("flip_h")),
                ("Сброс ориентации", self.reset_orientation),
            ],
        )
        tools.setSpacing(4)
        tools.addStretch()
        self.rect_measure = self.button("Прямоугольник",lambda:self.tool("measure"))
        self.rect_measure.setIcon(icon("M3 6h18v13H3z M3 2h18 M1 6v13","#ffbf52"))
        self.rect_measure.setShortcut(QKeySequence("Shift+R"))
        self.rect_measure.setToolTip("Измерить ширину и высоту · Shift+R · потяните мышью")
        old[1].setToolTip("Измерить длину · R · две точки")
        self.pointer_buttons["measure"] = self.rect_measure
        add(tools,*old[:2],self.rect_measure,*old[2:4],self.line_button,orientation)
        tools.addStretch()
        self.tool("pan")
        self.cursor_label.setStyleSheet("color:#98afc4;padding:5px")
        self.title_label.setStyleSheet(
            "color:#c7d4e4;font-weight:600;padding:7px;background:#171e28"
        )
        self.tabs.tabBar().hide()
        self.section = QComboBox()
        self.section.setObjectName("section")
        self.section.addItems([self.tabs.tabText(i) for i in range(self.tabs.count())])
        self.section.currentIndexChanged.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.section.setCurrentIndex)
        self.section.setCurrentIndex(self.tabs.currentIndex())
        self.inspector = QWidget()
        panel = QVBoxLayout(self.inspector)
        panel.setContentsMargins(4, 4, 4, 4)
        panel.addWidget(self.section)
        self.splitter.replaceWidget(2, self.inspector)
        panel.addWidget(self.tabs)
        self.tabs.show()
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizes([200, 1040, 332])
        for i in range(3):
            self.splitter.setStretchFactor(i, int(i == 1))
        proc = self.tabs.widget(0).widget().layout()
        grid = proc.takeAt(1).layout()
        take(grid)
        presets = group(
            "Все профили",
            [(n, lambda key=n: self.apply_profile(key)) for n in dv.PROFILES],
        )
        quick = QHBoxLayout()
        quick.setSpacing(4)
        for key in ("Оригинал", "PRO"):
            quick.addWidget(self.button(key, lambda n=key: self.apply_profile(n)))
        quick.addWidget(presets)
        proc.insertLayout(1, quick)
        proc.insertWidget(0, QLabel("Режим обработки"))
        advanced = QPushButton("Тонкая настройка")
        advanced.setCheckable(True)
        for i in range(5, 10):
            slider, spin = list(self.controls.values())[i]
            for obj in (proc.itemAt(4 + 2 * i).widget(), slider, spin):
                obj.hide()
                advanced.toggled.connect(obj.setVisible)
        for i in range(24, proc.count()):
            item = proc.itemAt(i)
            extras = (
                [item.widget()]
                if item.widget()
                else (
                    [
                        item.layout().itemAt(j).widget()
                        for j in range(item.layout().count())
                    ]
                    if item.layout()
                    else []
                )
            )
            for obj in extras:
                if obj:
                    obj.hide()
                    advanced.toggled.connect(obj.setVisible)
        advanced.setText("Расширенные настройки")
        proc.insertWidget(14, advanced)
        self.focus_mode = QComboBox()
        self.focus_mode.addItems(FILTERS)
        self.focus_mode.setToolTip(
            "Ctrl+E — включить или отключить усиление текущего кадра. Пробел на снимке — оригинал."
        )
        self.focus_power = QSlider(Qt.Orientation.Horizontal)
        self.focus_power.setRange(0, 100)
        self.focus_level = QLabel()
        self.focus_button = self.button("Шов  ·  Ctrl+E", self.toggle_focus)
        self.focus_button.setToolTip(
            "Вернуть предыдущую обработку без дополнительного фильтра"
        )
        self.focus_mode.activated.connect(self.select_focus)
        self.focus_power.valueChanged.connect(self.strength.setValue)
        focus_row = QHBoxLayout()
        focus_row.addWidget(self.focus_button)
        focus_row.addWidget(self.focus_mode, 1)
        proc.insertLayout(3, focus_row)
        power = QHBoxLayout()
        self.vision_button = self.button("VISION", self.vision_preset)
        self.vision_button.setToolTip(
            "PRO + VISION 65 % · Ctrl+Alt+V. Сбрасывает ручное окно текущего кадра."
        )
        self.vision_button.setStyleSheet("color:#52e5cf;font-weight:600")
        power.addWidget(self.vision_button)
        power.addWidget(self.focus_power, 1)
        power.addWidget(self.focus_level)
        proc.insertLayout(4, power)
        shortcut = QShortcut(QKeySequence("Ctrl+E"), self)
        shortcut.activated.connect(self.toggle_focus)
        self.shortcuts.append(shortcut)
        quiet = QHBoxLayout()
        self.quiet_button = QPushButton("Зерно ↓")
        self.quiet_button.setCheckable(True)
        self.quiet_button.setToolTip(
            "Ctrl+Shift+N — адаптивное подавление зерна. Слабые детали могут сгладиться. Для сверки удерживайте пробел на снимке."
        )
        self.quiet_power = QSlider(Qt.Orientation.Horizontal)
        self.quiet_power.setRange(1, 100)
        self.quiet_value = QLabel()
        self.quiet_power.setToolTip(
            "Сила дополнительного фильтра. Работает отдельно от шумоподавления профиля."
        )
        for item in (self.quiet_button, self.quiet_power, self.quiet_value):
            quiet.addWidget(item)
        proc.insertLayout(5, quiet)
        self.weld_job = None
        self.weld_generation = 0
        self.weld_button = QPushButton("SMART WELD")
        self.weld_button.setCheckable(True)
        self.weld_button.setToolTip(
            "Ctrl+W — искать область шва при смене кадра. Контур ориентировочный. Пробел на снимке скрывает его."
        )
        self.band_width = QSpinBox()
        self.band_width.setRange(50, 180)
        self.band_width.setSingleStep(5)
        self.band_width.setValue(100)
        self.band_width.setSuffix(" %")
        self.band_width.setToolTip(
            "Ширина зоны относительно расчётной. 100 % — исходная ширина."
        )
        self.band_width.setEnabled(False)
        self.band_width.valueChanged.connect(self.change_band)
        self.weld_button.toggled.connect(self.search_weld)
        self.weld_note = self.label("Ориентировочная область шва")
        self.weld_note.setStyleSheet("color:#77dbc8;font-size:11px")
        self.weld_note.setWordWrap(True)
        self.weld_note.hide()
        controls = QHBoxLayout()
        controls.addWidget(self.weld_button, 1)
        self.jump_weld = self.button("К шву", self.fit_weld)
        self.jump_weld.setToolTip(
            "Увеличить область шва · Ctrl+Shift+W. F4 — весь кадр"
        )
        self.jump_weld.setEnabled(False)
        jump = QShortcut(QKeySequence("Ctrl+Shift+W"), self)
        jump.activated.connect(self.fit_weld)
        self.shortcuts.append(jump)
        controls.addWidget(self.jump_weld)
        controls.addWidget(self.band_width)
        proc.insertLayout(6, controls)
        proc.insertWidget(7, self.weld_note)
        self.setup_bands(proc)
        self.view.split_reference = self.compare_view
        row_pro = QHBoxLayout()
        self.pro_button = self.button("VISION PRO", self.pro_preset)
        self.pro_button.setStyleSheet("background:#12645c;color:white;font-weight:bold")
        self.pro_button.setToolTip(
            "B · Умеренная чёткость 65 %. Сбрасывает ручное окно."
        )
        self.split_button = QPushButton("До / после")
        self.split_button.setCheckable(True)
        self.split_button.setShortcut(QKeySequence("Ctrl+B"))
        self.split_button.setToolTip(
            "Ctrl+B · Перетащите вертикальную линию. Слева исходное автоокно."
        )
        self.split_button.setStyleSheet(
            "QPushButton:checked{background:#166358;color:white}"
        )
        self.split_button.toggled.connect(self.toggle_divider)
        row_pro.addWidget(self.pro_button)
        self.ai_vision_button = self.button("AI VISION D", self.ai_preset)
        self.ai_vision_button.setStyleSheet("color:#ccbcff;border:1px solid #736995")
        self.ai_vision_button.setToolTip(
            "D · Экспериментальная локальная сеть, 65 %. Может изменить контуры. "
            "Проверьте исходное автоокно по Ctrl+B. Сбрасывает ручное окно."
        )
        row_pro.addWidget(self.ai_vision_button)
        row_pro.addWidget(self.split_button)
        proc.insertLayout(3, row_pro)
        self.hybrid_cache = HybridCache()
        quick = QHBoxLayout()
        self.hybrid_button = self.button("HYBRID", self.hybrid_preset)
        self.hybrid_button.setStyleSheet(
            "background:#12645c;color:white;font-weight:bold"
        )
        self.hybrid_button.setToolTip(
            "PRO 65 %. Сброс окна GV. Сохранить настройки ползунков кадра."
        )
        self.overview_button = self.button("Шов · обзор", lambda: self.select_focus(4))
        quick.addWidget(self.hybrid_button)
        quick.addWidget(self.overview_button)
        proc.insertLayout(4, quick)
        self.hybrid_box = QWidget()
        box = QVBoxLayout(self.hybrid_box)
        box.setContentsMargins(2, 0, 2, 0)
        box.setSpacing(3)
        self.hybrid_controls = []
        for label, default in zip(("Протяжённые", "Мелкие детали"), HYBRID_DEFAULTS):
            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 150)
            slider.setSingleStep(5)
            slider.setValue(default)
            value = QLabel(f"{default} %")
            value.setMinimumWidth(44)
            row.addWidget(QLabel(label))
            row.addWidget(slider, 1)
            row.addWidget(value)
            box.addLayout(row)
            self.hybrid_controls.append((slider, value))
            slider.valueChanged.connect(self.filter_changed)
        box.addWidget(self.button("Сбросить на 120 / 125", self.reset_hybrid))
        proc.insertWidget(7, self.hybrid_box)
        self.vision_cache = clean.FrameCache()
        self.max_box = QWidget()
        form = QVBoxLayout(self.max_box)
        form.setContentsMargins(2, 0, 2, 0)
        form.setSpacing(3)
        self.max_controls = []
        for key, title, low, high, default in clean.PARAMS:
            row = QHBoxLayout()
            row.addWidget(QLabel(title))
            row.addStretch()
            spin = QSpinBox()
            spin.setRange(low, high)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            row.addWidget(spin)
            row.addWidget(QLabel(f"/ {high}"))
            form.addLayout(row)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            slider.valueChanged.connect(self.max_changed)
            self.max_controls.append((slider, spin))
            form.addWidget(slider)
        form.addWidget(self.button("Сброс MAX · 127 / 1992 / 14929", self.reset_max))
        proc.insertWidget(7, self.max_box)
        row_clean = QHBoxLayout()
        row_clean.setSpacing(4)
        self.max_button = self.button("MAX", lambda: self.lab_preset(clean.MAX))
        self.max_button.setToolTip("Новое выравнивание MAX. Прежний MAX доступен в меню «Все профили».")
        self.clean_button = group("CLEAN", [
            (FILTERS[m], lambda n=m: self.lab_preset(n)) for m in clean.CLEAN
        ])
        self.clean_button.setStyleSheet("background:#12645c;color:white;font-weight:bold")
        self.clean_button.setToolTip("Три локальные сети. Сброс окна GV и профиля к PRO. Проверяйте по оригиналу.")
        self.clean_button.setObjectName("cleanMenu")
        self.smart_menu = group("SMART", [
            (FILTERS[m], lambda n=m: self.lab_preset(n)) for m in (18, 17)
        ])
        self.smart_menu.setToolTip("SMART MAX 02 · мелкие детали. 01 · усиление структуры. Сверяйте с оригиналом.")
        row_clean.addWidget(self.smart_menu)
        row_clean.addWidget(self.max_button)
        row_clean.addWidget(self.clean_button, 1)
        proc.insertLayout(5, row_clean)
        self.read_menu=group("Наборка и мерник",[
            ("SMART READ и RULER · весь кадр",lambda:SmartRead.launch(self)),
            ("SMART READ · текст в ROI",lambda:SmartRead.launch(self,True))])
        proc.insertWidget(6,self.read_menu)
        self.smart_report = self.button("Журнал", lambda: SmartReport.launch(self))
        self.smart_report.setObjectName("journal")
        self.smart_report.setToolTip("Запись в U и R с проверкой · Ctrl+Shift+R")
        report_shortcut = QShortcut(QKeySequence("Ctrl+Shift+R"), self)
        report_shortcut.activated.connect(self.smart_report.click)
        self.shortcuts.append(report_shortcut)
        for label in self.tabs.widget(self.page).findChildren(QLabel):
            if label.text().startswith("ТЕСТОВАЯ ВЕРСИЯ"):
                label.setText("Обведите дефект или проведите линию. Для координат сначала задайте две отметки мерника.")
        self.report_cards = self.button("Заключение по карточкам · Ctrl+Shift+P", lambda: ReportDraft.launch(self))
        card_layout = self.output.parentWidget().layout()
        card_layout.insertWidget(card_layout.indexOf(self.output)+1,
            self.button("Перейти к записи в Excel", self.smart_report.click))
        card_layout.insertWidget(card_layout.indexOf(self.output)+2, self.report_cards)
        report_key = QShortcut(QKeySequence("Ctrl+Shift+P"), self)
        report_key.activated.connect(self.report_cards.click)
        self.shortcuts.append(report_key)
        self.review = Review(self, head, icon)
        self.ai_button = self.button("AI · Центр", self.open_ai)
        self.ai_button.setToolTip("Статистика и выборки по архиву · Ctrl+Shift+A")
        self.ai_button.setStyleSheet(
            "color:#66e2c6;background:#173334;border:1px solid #296661"
        )
        head.insertWidget(head.indexOf(self.review.toggle) + 1, self.ai_button)
        self.root_button = self.button("SMART ROOT", lambda: SmartRoot20.launch(self))
        self.root_button.setToolTip("Экспериментальный поиск Fa и разметка DCM · Ctrl+Alt+R")
        self.root_button.setStyleSheet(self.ai_button.styleSheet())
        head.insertWidget(head.indexOf(self.ai_button)+1, self.root_button)
        root_key = QShortcut(QKeySequence("Ctrl+Alt+R"), self)
        root_key.activated.connect(self.root_button.click)
        self.shortcuts.append(root_key)
        ai_key = QShortcut(QKeySequence("Ctrl+Shift+A"), self)
        ai_key.activated.connect(self.open_ai)
        self.shortcuts.append(ai_key)
        self.options.layout().addWidget(
            self.button("Заменить контур по ROI", self.use_box)
        )
        seam_key = QShortcut(QKeySequence("Ctrl+W"), self)
        seam_key.activated.connect(self.weld_button.click)
        self.shortcuts.append(seam_key)

        for control in (self.gv_button, self.ai_button, self.root_button):
            head.removeWidget(control)
            control.hide()
        self.review.toggle.setText("Проверка")
        self.review.toggle.setToolTip("Проверить найденные индикации")
        self.measure_pro = self.button("Обвести дефект", lambda: ProTools.start(self))
        self.measure_pro.setIcon(icon("M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5M8 12h8M12 8v8","#69dfc8"))
        self.measure_pro.setToolTip("Прямоугольник → размер → карточка · Ctrl+Shift+M")
        self.measure_pro.setShortcut(QKeySequence("Ctrl+Shift+M"))
        self.analysis_menu = group("Анализ", [
            ("Качество кадра и области    Ctrl+Shift+Q", lambda: ProTools.show_quality(self)),
            ("Профиль GV    Ctrl+G", self.gv_button.click),
            ("Сумма пор на 100 мм", self.review.pore_sum),
            ("Чтение наборки и мерника", lambda: SmartRead.launch(self)),
            ("",None),
            ("Поиск Fa · эксперимент    Ctrl+Alt+R", self.root_button.click),
            ("Центр ИИ    Ctrl+Shift+A", self.open_ai),
            ("Обновить и открыть набор ИИ", lambda: ProTools.dataset(self)),
            ("",None),
            ("История записей Excel и отмена", lambda: SmartReport.history(self)),
        ])
        self.read_menu.hide()
        # Keep the original presets and their shortcuts. Only their presentation changes.
        for btn in (self.pro_button,self.ai_vision_button,self.max_button,self.smart_menu):
            btn.hide()
        self.looks = group("Режимы", [
            ("VISION PRO · чёткость",self.pro_button.click),
            ("AI VISION D · эксперимент",self.ai_vision_button.click),
            ("",None),
            ("Выравнивание MAX",self.max_button.click),
            ("SMART MAX 01 · структура",lambda: self.lab_preset(17)),
            ("SMART MAX 02 · детали",lambda: self.lab_preset(18)),
        ])
        row_pro.insertWidget(0,self.looks)
        row_clean.removeWidget(self.clean_button)
        row_pro.insertWidget(1,self.clean_button)
        self.clean_button.setStyleSheet("")
        self.clean_button.setToolTip("Пять вариантов обработки. Сверяйте с исходным кадром.")
        self.hybrid_button.setStyleSheet("")
        self.smart_report.setStyleSheet("background:#14554f;color:#f1fffb;border:1px solid #277f74;font-weight:bold")
        self.measure_pro.setStyleSheet("background:#193a42;color:#8bf3e0;border:1px solid #2f656c")
        self.inspector.setMinimumWidth(314)
        self.cards_button.setToolTip("Карточки индикаций и черновик U · Ctrl+K")
        self.review.toggle.setText("Поиск")
        self.review.toggle.setToolTip("Поиск и проверка индикаций")
        self.section.setItemText(self.page,"Карточки дефектов")
        self.analysis_menu.setToolTip("Контроль качества, профиль, сумма пор и обучение")
        self.analysis_menu.menu().insertAction(self.analysis_menu.menu().actions()[4],
            self.read_menu.menu().actions()[-1])
        qkey = QShortcut(QKeySequence("Ctrl+Shift+Q"),self)
        qkey.activated.connect(lambda: ProTools.show_quality(self))
        self.shortcuts.append(qkey)
        head.insertWidget(head.indexOf(self.cards_button),self.measure_pro)
        head.insertWidget(head.indexOf(self.review.toggle)+1,self.smart_report)
        head.insertWidget(head.indexOf(self.smart_report)+1,self.analysis_menu)
        self.quiet_button.toggled.connect(self.quiet_changed)
        self.quiet_power.valueChanged.connect(self.quiet_changed)
        key = QShortcut(QKeySequence("Ctrl+Shift+N"), self)
        key.activated.connect(self.quiet_button.click)
        self.shortcuts.append(key)
        self.sync_focus()
        proc.setSpacing(5)
        self.statusBar().showMessage(
            "Ctrl+O   Открыть снимок      ·      Tab   Скрыть панели      ·      F11   Полный экран"
        )

    def apply_orientation(self):
        super().apply_orientation()
        if hasattr(self, "review") and self.review.active and self.review.idx >= 0:
            self.review.select(self.review.idx)

    def toggle_panels(self):
        visible = self.left_panel.isHidden()
        self.left_panel.setVisible(visible)
        self.tabs.setVisible(visible and not self.review.active)
        self.inspector.setVisible(visible)

    def toggle_divider(self, enabled):
        if enabled and self.compare_view.isVisible():
            super().toggle_compare()
        self.view.split_enabled = enabled
        self.view.split_drag = False
        self.view.split_cache = None
        self.view.update()
        self.view.setFocus()

    def toggle_compare(self):
        if hasattr(self, "split_button"):
            self.split_button.setChecked(False)
        super().toggle_compare()

    def lab_preset(self, mode):
        if self.raw is None or self.current_record() is None:
            return
        if mode in SmartMax.MODES and not SmartMax.supported(self.raw):
            return self.info_message("SMART MAX · нужен непостоянный кадр от 16×16.")
        self.apply_profile("PRO")
        self.quiet_button.setChecked(False)
        self.strength.setValue(100)
        self.filter_mode.setCurrentIndex(mode)
        self.view.setFocus()

    def set_max_values(self, values):
        for (slider, spin), value in zip(self.max_controls, values):
            old = slider.blockSignals(True)
            slider.setValue(value)
            spin.setValue(value)
            slider.blockSignals(old)

    def max_changed(self, *_):
        fr = self.current_record()
        if self.raw is None or fr is None or self.filter_mode.currentIndex() != clean.MAX:
            return
        for param, (slider, _) in zip(clean.PARAMS, self.max_controls):
            fr[param[0]] = slider.value()
        self.queue_render()

    def reset_max(self):
        self.set_max_values(clean.values({}))
        self.max_changed()

    def hybrid_preset(self):
        if self.raw is None:
            return
        self.apply_profile("PRO")
        self.quiet_button.setChecked(False)
        self.strength.setValue(65)
        self.filter_mode.setCurrentIndex(HYBRID)
        self.view.setFocus()

    def set_hybrid_values(self, values):
        for (slider, label), value in zip(self.hybrid_controls, values):
            old = slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(old)
            label.setText(f"{value} %")

    def reset_hybrid(self):
        self.set_hybrid_values(HYBRID_DEFAULTS)
        self.filter_changed()

    def pro_preset(self):
        if self.raw is None:
            return
        self.apply_profile("PRO")
        self.quiet_button.setChecked(False)
        self.strength.setValue(65)
        self.filter_mode.setCurrentIndex(8)
        self.view.setFocus()

    def ai_preset(self):
        if self.raw is None:
            return
        self.apply_profile("PRO")
        self.quiet_button.setChecked(False)
        self.strength.setValue(65)
        self.filter_mode.setCurrentIndex(9)
        self.view.setFocus()

    def vision_preset(self):
        if self.raw is None:
            return
        self.apply_profile("PRO")
        self.quiet_button.setChecked(False)
        self.strength.setValue(65)
        self.filter_mode.setCurrentIndex(6)
        self.view.setFocus()

    def gap_sync(self):
        if not hasattr(self, "gap_label"):
            return
        fr = self.current_record() if self.raw is not None else None
        gap = (fr or {}).get("thermal_gap")
        self.gap_reset.setEnabled(bool(gap))
        self.gap_button.setEnabled(bool(fr and fr["lines"]))
        msg = "Проведите линию поперёк зазора и проверьте масштаб объекта."
        if gap:
            msg = gap_text(gap)
            if gap["scale"] != self.scale.value() or gap["line"] not in fr["lines"]:
                msg += "\nЛиния или масштаб изменены. Измерьте повторно."
        self.gap_label.setText(msg)

    def gap_measure(self, index=-1):
        fr = self.current_record()
        if self.raw is None or not fr or not fr["lines"]:
            return
        scale = self.scale.value()
        if not scale:
            self.info_message("Сначала откалибруйте масштаб объекта по мернику.")
            return
        gap = gap_value(fr["lines"][index], scale)
        if not gap:
            self.info_message("Проверьте длину линии и масштаб.")
            return
        prompt = (
            gap_text(gap)
            + "\n\nПодтвердите масштаб в плоскости объекта и применимость диапазона. Сохранить H для этой экспозиции?"
        )
        if fr.get("thermal_gap"):
            prompt += "\nПрежняя запись H будет заменена."
        if (
            QMessageBox.question(
                self,
                "Тепловой зазор",
                prompt,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        if (
            fr is self.current_record()
            and gap["line"] in fr["lines"]
            and scale == self.scale.value()
        ):
            fr["thermal_gap"] = gap
            self.gap_sync()
            self.mark_dirty()
            self.tabs.setCurrentIndex(1)

    def gap_clear(self):
        fr = self.current_record()
        if (
            fr
            and fr.get("thermal_gap")
            and QMessageBox.question(
                self,
                "Тепловой зазор",
                "Удалить запись H этой экспозиции?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            fr.pop("thermal_gap", None)
            self.gap_sync()
            self.mark_dirty()

    def update_line_button(self):
        super().update_line_button()
        fr = self.current_record()
        if fr and fr.get("measure_boxes"):
            self.line_button.setText(("Скрыты" if self.lines_hidden else "Замеры")+f" · {len(fr['lines'])+len(fr['measure_boxes'])}")

    def update_overlays(self):
        super().update_overlays()
        fr = self.current_record()
        self.view.measure_boxes = () if self.lines_hidden or not fr else fr.get("measure_boxes",())
        self.view.update()

    def populate_lines(self, menu, hit):
        if getattr(menu,"rect_submenu",None) is not None:
            menu.rect_submenu.deleteLater()
            menu.rect_submenu=None
        super().populate_lines(menu, hit)
        fr = self.current_record()
        boxes = list(fr.get("measure_boxes",[])) if fr else []
        if boxes:
            snap = self.frame_token
            def remove(idx):
                if snap!=self.frame_token or self.current_record() is not fr or fr.get("measure_boxes")!=boxes:
                    return
                try:
                    self.apply_change("measure_boxes",boxes[:idx]+boxes[idx+1:])
                    self.update_overlays()
                    self.update_measurements()
                except Exception as exc:
                    self.error(str(exc))
            menu.addSeparator()
            sub = QMenu("Удалить прямоугольник",menu)
            menu.rect_submenu = sub
            menu.addMenu(sub)
            for idx,box in enumerate(boxes):
                title = " × ".join(box_labels(self.view.pitch,box,self.view.rotation))
                sub.addAction(f"№ {idx+1}   {title}").triggered.connect(lambda checked=False,i=idx:remove(i))
            if not fr.get("lines"):
                menu.addAction("Показать замеры" if self.lines_hidden else "Скрыть замеры").triggered.connect(self.toggle_lines)
                menu.addAction("Переключить подписи").triggered.connect(self.toggle_measurement_labels)
            menu.addAction("Калибровка и измерения").triggered.connect(lambda:self.tabs.setCurrentIndex(1))
        if hit is None:
            return
        token = self.frame_token

        def choose(index):
            if token != self.frame_token:
                return
            self.gv_dock.show()
            self.selector.setCurrentIndex(hit)
            self.band.setCurrentIndex(index)

        menu.addSeparator()
        line = list(self.current_record()["lines"][hit])

        def measure_selected():
            if (
                token == self.frame_token
                and hit < len(self.current_record()["lines"])
                and self.current_record()["lines"][hit] == line
            ):
                self.gap_measure(hit)

        menu.addAction("Дефект по этой линии…").triggered.connect(
            lambda checked=False: ReportDraft.add_line(self, hit, token, line)
        )
        menu.addAction("Заключение по карточкам…").triggered.connect(
            lambda checked=False: ReportDraft.launch(self) if self.frame_token == token else None
        )
        menu.addAction("H · Тепловой зазор").triggered.connect(measure_selected)
        for i, width in enumerate(WIDTHS):
            action = menu.addAction(f"Профиль GV · {width} px")
            action.triggered.connect(lambda checked=False, j=i: choose(j))

    def start_snr(self):
        if self.raw is None:
            return
        self.tool("roi")
        self.view.picking = "SNR"
        self.choose_snr.setText("Щёлкните…")
        self.statusBar().showMessage(
            "Щёлкните по центру области SNR. Правая кнопка отменяет выбор."
        )

    def set_xy(self, x, y):
        w, h = SIZES[self.size_box.currentIndex()]
        for spin, value, limit in (
            (self.sx, x, self.raw.shape[1] - w),
            (self.sy, y, self.raw.shape[0] - h),
        ):
            spin.blockSignals(True)
            spin.setRange(0, max(0, limit))
            spin.setValue(value)
            spin.blockSignals(False)

    def size_changed(self, *args):
        if self.raw is None:
            return
        old = self.view.snr_rect
        if old:
            self.place_snr(old[0] + old[2] // 2, old[1] + old[3] // 2)
        else:
            self.set_xy(self.sx.value(), self.sy.value())

    def place_snr(self, x, y):
        if self.raw is None:
            return
        w, h = SIZES[self.size_box.currentIndex()]
        self.set_xy(x - w // 2, y - h // 2)
        self.measure()

    def measure(self, *args):
        if self.raw is None:
            return
        self.cancel_pick()
        fr = self.current_record()
        x, y = self.sx.value(), self.sy.value()
        w, h = SIZES[self.size_box.currentIndex()]
        if w > self.raw.shape[1] or h > self.raw.shape[0]:
            self.view.snr_rect = None
            self.view.update()
            self.snr_info.setText("Кадр меньше выбранного окна")
            return
        fr["gv_snr"] = [x, y, w, h]
        self.mark_dirty()
        self.sync_snr()

    def clear_snr(self):
        self.cancel_pick()
        fr = self.current_record()
        if fr is not None:
            fr.pop("gv_snr", None)
            self.mark_dirty()
        self.sync_snr()

    def sync_snr(self, *args):
        self.view.snr_rect = None
        self.view.update()
        self.snr_info.setText("Выберите размер и укажите центр или координаты.")
        if (
            self.raw is None
            or not self.gv_dock.isVisible()
            or self.side.currentWidget() != self.snr_page
        ):
            return
        rect = self.current_record().get("gv_snr")
        if not rect:
            self.set_xy(0, 0)
            return
        x, y, w, h = rect
        try:
            m, s, r, med = snr_raw(self.raw, x, y, w, h)
        except ValueError as exc:
            self.snr_info.setText(str(exc))
            return
        self.size_box.blockSignals(True)
        self.size_box.setCurrentIndex(SIZES.index((w, h)))
        self.size_box.blockSignals(False)
        self.set_xy(x, y)
        self.view.snr_rect = (x, y, w, h, r)
        self.snr_info.setText(
            f"GV {number(m)}    σ {number(s)}\nSNR GV {number(r)}    Медиана по линиям {number(med)}"
        )
        self.snr_info.setToolTip(
            "Среднее / σ по всем пикселям и медиана отношений по короткой стороне. σ с делителем N. При нулевой σ показано тире."
        )

    def visibility(self, visible):
        self.gv_button.setChecked(visible)
        if not visible:
            self.cancel_pick()
        self.sync_gv()

    def cancel_pick(self):
        if self.view.picking:
            self.tool("pan")

    def tool(self, name):
        if name=="measure" and getattr(self,"review",None) and self.review.active:
            self.review.toggle.setChecked(False)
        if getattr(self.view, "picking", None) == "manual":
            self.review.add_box.setText("+  Обвести вручную")
        self.view.picking = None
        if hasattr(self, "choose_snr"):
            self.choose_snr.setText("Указать центр")
        super().tool(name)
        if name=="measure":
            self.statusBar().showMessage("Протяните рамку по диагонали · ПКМ отменяет выделение · R для линейки")
        for key, btn in getattr(self, "pointer_buttons", {}).items():
            btn.setProperty("active", name == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.update()
        if hasattr(self, "a_button"):
            self.a_button.setText("A · Объект")
            self.b_button.setText("B · Фон")

    def pick(self, name):
        if self.raw is None:
            return
        self.tool("roi")
        self.view.picking = name
        (self.a_button if name == "A" else self.b_button).setText(name + " · Выделите…")
        self.statusBar().showMessage(
            "Выделите прямоугольник "
            + name
            + " на снимке. Правый клик отменяет выделение."
        )

    def on_selection(self, kind, data):
        if kind=="measure":
            fr=self.current_record()
            if fr is None or self.raw is None or self.space_held:
                return
            x,y,a,b=data
            if not (0<=x<a<=self.raw.shape[1] and 0<=y<b<=self.raw.shape[0]):
                return
            try:
                self.lines_hidden=False
                self.apply_change("measure_boxes",[*fr.get("measure_boxes",[]),list(data)])
                self.update_overlays()
                self.update_measurements()
                self.statusBar().showMessage(" × ".join(box_labels(self.view.pitch,data,self.view.rotation))+"   ·   "+self.view.pitch[2],6000)
            except Exception as exc:
                self.error(str(exc))
            return
        if kind == "roi" and self.view.picking == "pro":
            ProTools.finish(self,data)
            return
        if kind == "roi" and self.view.picking == "manual":
            self.review.finish_manual(data)
            return
        if kind == "roi" and self.view.picking:
            fr = self.current_record()
            if fr is not None and self.raw is not None:
                fr.setdefault("gv_regions", {})[self.view.picking] = list(data)
                self.mark_dirty()
            self.tool("pan")
            self.refresh_regions()
            return
        tab = self.tabs.currentIndex()
        super().on_selection(kind, data)
        if kind == "line" and self.gv_dock.isVisible():
            self.tabs.setCurrentIndex(tab)
            self.selector.setCurrentIndex(self.selector.count() - 1)

    def fit_weld(self):
        view = self.view
        if not view.weld_tracks or view.image is None:
            return
        vertical, tracks = view.weld_tracks
        x0 = min(float(u.min()) for u, v, r in tracks)
        x1 = max(float(u.max()) for u, v, r in tracks)
        y0 = min(float((v - r * view.weld_width).min()) for u, v, r in tracks)
        y1 = max(float((v + r * view.weld_width).max()) for u, v, r in tracks)
        if vertical:
            x0, y0, x1, y1 = y0, x0, y1, x1
        view.center_x = (x0 + x1) / 2
        view.center_y = (y0 + y1) / 2
        dx, dy = max(1, x1 - x0), max(1, y1 - y0)
        if view.rotation % 180:
            dx, dy = dy, dx
        view.set_zoom(0.84 * min(view.width() / dx, view.height() / dy))
        view.setFocus()

    def change_band(self, value):
        self.view.weld_width = value / 100.0 * (1 + self.margin_band.value() / 50.0)
        if self.view.weld_tracks and self.raw is not None:
            self.current_record()["weld_pct"] = value
            self.mark_dirty()
            self.changed_shape()
        self.view.update()

    def reset_weld(self):
        self.inside_only.setChecked(False)
        self.weld_warning = ""
        self.edit_band.setChecked(False)
        self.edits.clear()
        self.options.hide()
        self.view.drag_band = None
        self.weld_generation += 1
        if self.weld_job is not None:
            self.weld_job.cancel()
            self.weld_job = None
        self.jump_weld.setEnabled(False)
        self.view.weld_tracks = None
        self.find_hints()
        self.view.update()
        self.band_width.setEnabled(False)
        self.weld_note.setVisible(self.weld_button.isChecked())
        self.weld_note.setText("Ожидание снимка")

    def search_weld(self, *args):
        self.reset_weld()
        if self.raw is not None and self.inside_only.isChecked():
            self.render_band()
        if self.raw is None or not self.weld_button.isChecked():
            return
        fr = self.current_record()
        default = (
            0 if fr.get("manual_weld") or "weld_pct" in fr else SmartWeld.DEFAULT_MARGIN
        )
        self.margin_band.setValue(fr.get("weld_margin", default))
        self.band_width.setValue(fr.get("weld_pct", 100))
        self.change_band(self.band_width.value())
        key = (self.frame_token, self.weld_generation)
        self.weld_note.setText("Поиск по исходным GV…")

        def finish(result, message=None):
            if key != (self.frame_token, self.weld_generation):
                return
            self.weld_job = None
            self.weld_warning = message or ""
            try:
                self.view.weld_tracks = WeldTools.validated(result, self.raw.shape)
            except (TypeError, ValueError, IndexError, OverflowError):
                self.view.weld_tracks = None
                self.weld_warning = "Неверная геометрия. Сбросьте контур."
            result = self.view.weld_tracks
            self.ready_shape()
            self.view.weld_hidden = self.space_held
            self.view.update()
            self.jump_weld.setEnabled(result is not None)
            self.band_width.setEnabled(result is not None)
            if result is None:
                self.weld_note.setText(
                    self.weld_warning or "Шов не найден. Задайте ROI."
                )
            else:
                self.guard_band()

            if result is None:
                self.review.sync()

        if fr.get("manual_weld"):
            finish(fr["manual_weld"], "Ручной контур кадра.")
            return
        self.weld_job = self.submit(
            SmartWeld.locate,
            (self.raw, self.frames[self.index]["photo"], smart_overview),
            lambda answer: finish(*answer),
            lambda reason: finish(None, "Ошибка поиска: " + reason),
            background=True,
        )

    def open_ai(self):
        if not self.save_record():
            return
        dialog = AICenter.Center(self)
        dialog.exec()
        row = dialog.target
        dialog.deleteLater()
        if row:
            self.open_ai_row(row)

    def open_ai_row(self, row):
        if self.review.active:
            self.review.toggle.click()
        token = self.file_token
        self.add_files([row["path"]], True)
        if self.file_token != token and self.stamp == row["stamp"]:
            self.ai_pending = (self.file_token, row)

    def focus_ai_row(self, token, frame_token, row):
        if (token, frame_token) != (
            self.file_token,
            self.frame_token,
        ) or self.raw is None:
            return
        if row["exposure"] != self.index + 1:
            self.ai_pending = (token, row)
            self.exposures.setCurrentRow(row["exposure"] - 1)
            return
        if row["box"]:
            self.review.toggle.setChecked(True)
            self.review.mode.setCurrentIndex(
                1
                if row["mode"] == "group"
                else FIELDS.index(row["mode"]) if row["mode"] in FIELDS else 0
            )
            self.review.group_only.setChecked(row["key"].startswith("group:"))
            self.review.sync_keep(row["key"])
            if (
                self.review.idx >= 0
                and self.review.items[self.review.idx][0] == row["key"]
            ):
                self.review.focus()
            else:
                self.statusBar().showMessage(
                    "Состав меток изменился. Обновите центр AI."
                )

    def update_source_info(self):
        super().update_source_info()
        self.search_weld()
        pending = getattr(self, "ai_pending", None)
        self.ai_pending = None
        if pending and pending[0] == self.file_token:
            token, row = pending
            frame = self.frame_token
            QTimer.singleShot(0, lambda: self.focus_ai_row(token, frame, row))

    def refresh_image(self):
        self.view.weld_hidden = self.space_held
        super().refresh_image()

    def read_record(self):
        super().read_record()
        # Never reinterpret settings on an existing card, including mode 7.
        if self.record_path.exists():
            return
        keys = ("mode", "gamma", "shift", "width", "sharp", "noise", "local")
        for frame in self.record["frames"]:
            frame["settings"].update(zip(keys, dv.PROFILES["PRO"]))
            frame.update(
                gv_filter=HYBRID,
                gv_last_mode=HYBRID,
                gv_strength=65,
                hybrid_long=120,
                hybrid_fine=125,
            )

    def select_file(self, *args):
        self.cancel_pick()
        token = self.file_token
        super().select_file(*args)
        if token != self.file_token:
            self.reset_weld()
        self.sync_gv()

    def select_frame(self, index):
        self.cancel_pick()
        token = self.frame_token
        super().select_frame(index)
        if token != self.frame_token:
            self.reset_weld()
        self.sync_gv()

    def update_measurements(self):
        super().update_measurements()
        fr=self.current_record()
        if self.raw is not None and fr and 0<=self.index<len(self.frames):
            pitch=display_pitch(self.frames[self.index],self.scale.value())
            self.view.pitch=pitch
            info=[]
            if pitch[2]=="DCM":
                info.append("≈ по DCM · проверьте масштаб объекта по мернику")
                for i,(x,y,a,b) in enumerate(fr["lines"],1):
                    info.append(f"Линия {i}   "+length_label(pitch,a-x,b-y))
            for i,box in enumerate(fr.get("measure_boxes",[]),1):
                info.append(f"Рамка {i} (оси снимка)   "+" × ".join(box_labels(pitch,box)))
            if info:
                if not fr["lines"]:
                    self.line_info.clear()
                self.line_info.appendPlainText("\n".join(info))
            self.view.update()
        self.sync_gv()

    def sync_gv(self):
        self.gap_sync()
        if not hasattr(self, "gv_button"):
            return
        fr = self.current_record()
        ready = self.raw is not None and fr is not None
        for widget in (self.side, self.new_line, self.selector):
            widget.setEnabled(ready)
        for control, value in (
            (self.filter_mode, fr.get("gv_filter", 0) if ready else 0),
            (self.strength, fr.get("gv_strength", 60) if ready else 60),
        ):
            control.blockSignals(True)
            if control is self.filter_mode:
                control.setCurrentIndex(value)
            else:
                control.setValue(value)
            control.blockSignals(False)
        if hasattr(self, "max_controls"):
            self.set_max_values(clean.values(fr or {}))
        if hasattr(self, "hybrid_controls"):
            self.set_hybrid_values(hybrid_values(fr or {}))
        self.amount.setText(f"{self.strength.value()} %")
        self.strength.setEnabled(self.filter_mode.currentIndex() > 0)
        self.sync_focus()
        old = self.selector.currentData()
        self.selector.blockSignals(True)
        self.selector.clear()
        if ready and self.gv_dock.isVisible():
            for i, line in enumerate(fr["lines"], 1):
                self.selector.addItem(f"Линия № {i}", tuple(line))
            idx = next(
                (i for i, line in enumerate(fr["lines"]) if tuple(line) == old),
                self.selector.count() - 1,
            )
            self.selector.setCurrentIndex(idx)
        self.selector.blockSignals(False)
        self.sync_snr()
        self.refresh_profile()
        self.refresh_regions()

    def refresh_profile(self, *args):
        self.view.marker = None
        self.view.update()
        self.csv_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.graph.bounds = None
        self.graph.assign(None, 0)
        self.readout.setText(
            "GV до обработки · Шаг вдоль линии до 1 px. Повторные пиксели возможны."
        )
        self.summary.setText("Выберите снимок" if self.raw is None else "Нужна линия")
        if self.raw is None or self.selector.currentIndex() < 0:
            return
        try:
            data = profile(
                self.raw, self.selector.currentData(), WIDTHS[self.band.currentIndex()]
            )
        except ValueError as exc:
            self.summary.setText(str(exc))
            return
        if self.axis.currentIndex() == 1:
            self.graph.bounds = tuple(self.stats[:2])
        elif self.axis.currentIndex() == 2:
            self.graph.bounds = (
                min(0.0, float(data[3].min())),
                max(0.0, float(data[3].max())),
            )
        self.copy_button.setEnabled(True)
        self.graph.assign(data, self.scale.value())
        self.csv_button.setEnabled(True)
        g = data[3]
        self.summary.setText(
            f"GV   min {number(g.min())}    max {number(g.max())}    среднее {number(g.mean())}"
        )
        self.inspect_sample(-1)

    def inspect_sample(self, i):
        data = self.graph.data
        self.view.marker = None
        if data is not None:
            d, x, y, g = data
            if i >= 0:
                self.view.marker = (int(x[i]), int(y[i]))
                mm = (
                    f"   {number(d[i]*self.graph.scale)} мм" if self.graph.scale else ""
                )
                self.readout.setText(
                    f"{number(d[i])} px{mm}     X {x[i]}    Y {y[i]}     GV {g[i]:.9g}"
                )
            else:
                self.readout.setText(
                    f"{len(g)} отсчётов  ·  Размах GV {number(np.ptp(g))}  ·  Наведите курсор на график"
                )
        self.view.update()

    def copy_samples(self):
        if self.graph.data is None:
            return
        scale = self.graph.scale
        rows = ["Экспозиция\tЛиния\tПуть px\tПуть мм\tX px\tY px\tGV"]
        width = WIDTHS[self.band.currentIndex()]
        if width > 1:
            rows[0] = rows[0][:-2] + f"Среднее GV, полоса {width} px"
        for d, x, y, g in zip(*self.graph.data):
            values = (
                self.index + 1,
                self.selector.currentIndex() + 1,
                float(d),
                float(d * scale) if scale else "",
                int(x),
                int(y),
                float(g),
            )
            rows.append("\t".join(str(v).replace(".", ",") for v in values))
        QApplication.clipboard().setText("\n".join(rows))
        self.statusBar().showMessage(
            f"Профиль скопирован. Отсчётов: {len(rows)-1}", 3000
        )

    def save_profile_csv(self):
        if self.graph.data is None:
            return
        i = self.selector.currentIndex() + 1
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Профиль GV в новый CSV",
            str(Path.home() / f"{self.path.stem}_E{self.index+1}_L{i}.csv"),
            "CSV (*.csv)",
        )
        if not dest:
            return
        try:
            dv.verify_source(self.path, self.stamp)
            export_profile(
                dest,
                self.graph.data,
                self.graph.scale,
                self.index + 1,
                i,
                WIDTHS[self.band.currentIndex()],
            )
            self.statusBar().showMessage("Профиль GV сохранён", 3000)
        except FileExistsError:
            self.error("Файл существует. Выберите новое имя.")
        except Exception as exc:
            self.error(exc)

    def clear_regions(self):
        fr = self.current_record()
        self.cancel_pick()
        if fr is not None:
            fr.pop("gv_regions", None)
            self.mark_dirty()
        self.refresh_regions()

    def refresh_regions(self):
        fr = self.current_record()
        regions = (
            fr.get("gv_regions", {})
            if self.raw is not None and fr and self.gv_dock.isVisible()
            else {}
        )
        self.view.regions = regions
        self.view.update()
        stats = {}
        for name, label in self.stats_labels.items():
            label.setText(name + "   Выделите область")
            if name in regions:
                try:
                    stats[name] = region_stats(self.raw, regions[name])
                except ValueError:
                    label.setText(name + "   Проверьте границы")
                    continue
                n, m, s = stats[name]
                label.setText(f"{name}   GV {number(m)}    σ {number(s)}    {n} px")
        self.result.setText("Выделите объект A и фон B на одном кадре.")
        if len(stats) == 2:
            delta, pct = contrast(stats["A"], stats["B"])
            text = number(pct) + " %" if pct is not None else "не определён (B = 0)"
            ratio = cnr(stats["A"], stats["B"])
            display = number(ratio) if ratio is not None else "не определён (σ B = 0)"
            self.result.setText(
                f"ΔGV  {number(delta)}    ·    Контраст  {text}\nCNR (A/B)  {display}"
            )

    def sync_quiet(self):
        fr = self.current_record() if self.raw is not None else None
        enabled = bool(fr and fr.get("quiet_on", False))
        amount = int((fr or {}).get("quiet_power", 30))
        for widget, value, setter in (
            (self.quiet_button, enabled, self.quiet_button.setChecked),
            (self.quiet_power, amount, self.quiet_power.setValue),
        ):
            old = widget.blockSignals(True)
            setter(value)
            widget.blockSignals(old)
        self.quiet_button.setEnabled(fr is not None)
        self.quiet_power.setEnabled(enabled)
        self.quiet_value.setText(
            f"{self.quiet_power.value()} %" if enabled else "выкл."
        )

    def quiet_changed(self, *args):
        fr = self.current_record()
        if self.raw is None or fr is None:
            return
        fr["quiet_on"] = self.quiet_button.isChecked()
        fr["quiet_power"] = self.quiet_power.value()
        self.sync_quiet()
        self.queue_render()
        if self.sender() is self.quiet_button:
            self.view.setFocus()

    def sync_focus(self):
        if not hasattr(self, "focus_mode"):
            return
        ready = self.raw is not None and self.current_record() is not None
        mode = self.filter_mode.currentIndex()
        self.sync_quiet()
        if hasattr(self, "hybrid_box"):
            self.hybrid_box.setVisible(ready and mode == HYBRID)
            self.hybrid_button.setEnabled(ready)
            self.overview_button.setEnabled(ready)
        if hasattr(self, "clean_button"):
            self.max_button.setEnabled(ready)
            self.smart_menu.setEnabled(ready)
            self.clean_button.setEnabled(ready)
            self.max_box.setVisible(ready and mode == clean.MAX)
            full_max = ready and (mode == clean.MAX or mode in SmartMax.MODES) and self.strength.value() == 100
            self.mode.setEnabled(not full_max)
            for pair in self.controls.values():
                for widget in pair:
                    widget.setEnabled(not full_max)
        self.focus_mode.setEnabled(ready)
        self.focus_mode.setCurrentIndex(mode)
        self.focus_power.blockSignals(True)
        self.focus_power.setValue(self.strength.value())
        self.focus_power.blockSignals(False)
        self.focus_level.setText(f"{self.strength.value()} %")
        self.focus_button.setText("Выкл · Ctrl+E" if mode else "Усилить · Ctrl+E")
        self.focus_button.setEnabled(ready)
        self.focus_power.setEnabled(ready and mode > 0)

    def select_focus(self, mode):
        if mode and not self.strength.value():
            self.strength.setValue(60)
        self.filter_mode.setCurrentIndex(mode)
        self.view.setFocus()

    def toggle_focus(self):
        fr = self.current_record()
        if self.raw is None or fr is None:
            return
        mode = fr.get("gv_last_mode", 4)
        self.select_focus(
            0
            if self.filter_mode.currentIndex()
            else (mode if mode in range(1, len(FILTERS)) else 4)
        )

    def apply_profile(self, name):
        if hasattr(self, "filter_mode") and self.filter_mode.currentIndex() >= clean.MAX:
            self.filter_mode.setCurrentIndex(0)
        if name == "Оригинал" and hasattr(self, "filter_mode"):
            self.filter_mode.setCurrentIndex(0)
            self.quiet_button.setChecked(False)
        super().apply_profile(name)

    def filter_changed(self, *args):
        fr = self.current_record()
        if self.raw is None or fr is None:
            return
        fr["gv_filter"] = self.filter_mode.currentIndex()
        fr["gv_strength"] = self.strength.value()
        if fr["gv_filter"] == HYBRID:
            for key, (slider, label) in zip(
                ("hybrid_long", "hybrid_fine"), self.hybrid_controls
            ):
                fr[key] = slider.value()
                label.setText(f"{fr[key]} %")
        self.strength.setEnabled(bool(fr["gv_filter"]))
        self.amount.setText(f"{fr['gv_strength']} %")
        if fr["gv_filter"]:
            fr["gv_last_mode"] = fr["gv_filter"]
        self.sync_focus()
        self.queue_render()

    def submit(self, function, arguments, success, failure=None, background=False):
        if function is dv.process_image:
            fr = self.current_record() or {}
            mode = fr.get("gv_filter", 0)
            strength = fr.get("gv_strength", 40)
            if mode == clean.MAX or mode in clean.CLEAN or mode in SmartMax.MODES:
                opts = dict(arguments[3], _vision_cache=self.vision_cache)
                if mode == clean.MAX:
                    opts.update({item[0]: value for item, value in zip(clean.PARAMS, clean.values(fr))})
                arguments = (*arguments[:3], opts, *arguments[4:])
            if mode == HYBRID:
                long_gain, fine_gain = hybrid_values(fr)
                opts = dict(
                    arguments[3],
                    hybrid_long=long_gain,
                    hybrid_fine=fine_gain,
                    _hybrid_cache=self.hybrid_cache,
                )
                arguments = (*arguments[:3], opts, *arguments[4:])
            if self.restrict_band():
                arguments = (
                    self.original,
                    self.view.weld_tracks,
                    self.view.weld_width,
                    fr.get("quiet_power", 30) if fr.get("quiet_on") else 0,
                    mode,
                    strength,
                    *arguments,
                )
                function = render_inside
            elif fr.get("quiet_on"):
                arguments = (fr.get("quiet_power", 30), mode, strength, *arguments)
                function = render_quiet
            elif mode in range(1, len(FILTERS)) and strength:
                arguments = (mode, strength, *arguments)
                function = render_filtered
        return super().submit(function, arguments, success, failure, background)

    def update_title(self):
        super().update_title()
        fr = self.current_record()
        if self.raw is not None and fr and not self.space_held:
            mode = fr.get("gv_filter", 0)
            strength = fr.get("gv_strength", 40)
            if mode in SmartMax.MODES and not SmartMax.supported(self.raw):
                self.title_label.setText(self.title_label.text() + " · SMART MAX недоступен, базовый профиль")
                return
            if mode in range(1, len(FILTERS)) and strength:
                self.title_label.setText(
                    self.title_label.text()
                    + f"  ·  {FILTERS[mode]} {strength}%"
                    + ("  ·  %d / %d" % hybrid_values(fr) if mode == HYBRID else "")
                )

            if fr.get("quiet_on"):
                self.title_label.setText(
                    self.title_label.text()
                    + f"  ·  Зерно ↓ {fr.get('quiet_power',30)}%"
                )

            if self.restrict_band():
                self.title_label.setText(
                    self.title_label.text()
                    + (
                        " · Только шов"
                        if self.view.weld_tracks
                        else " · Оригинал без зоны"
                    )
                )


def install_icon(app):
    from PySide6.QtGui import QIcon

    path = Path(__file__).resolve().with_name("RedUsersLab.ico")
    icon = QIcon(str(path))
    if icon.pixmap(32, 32).isNull():
        return False
    app.setWindowIcon(icon)
    return True


def main():
    if "--smoke-test" in sys.argv:
        import tempfile, os

        with tempfile.TemporaryDirectory() as folder:
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            app = QApplication([])
            if not install_icon(app):
                raise RuntimeError("RedUsersLab.ico failed to load")
            app.setApplicationName("VisionSmoke_" + Path(folder).name)
            app.setOrganizationName("RedUsersLabTests")
            import SmartVerify
            if not callable(SmartVerify.launch):
                raise RuntimeError("SMART VERIFY startup failed")
            w = RedUsersLab153()
            if not hasattr(w,"measure_pro") or w.smart_report.text()!="Журнал":
                raise RuntimeError("PRO controls unavailable")
            if w.root_button.text()!="SMART ROOT" or not np.isfinite(SmartRoot20.scores(np.zeros((1,14)))).all():
                raise RuntimeError("SMART ROOT startup failed")
            w.show()
            app.processEvents()
            import time

            center = AICenter.Center(w)
            center.show()
            deadline = time.monotonic() + 10
            while center.task and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            if center.task or not center.code.count():
                raise RuntimeError("AI center smoke test failed")
            center.reject()
            import MacroRK
            from PySide6.QtPdfWidgets import QPdfView

            history = MacroRK.ReportHistory(w)
            if not isinstance(history.viewer, QPdfView):
                raise RuntimeError("Qt PDF unavailable")
            history.close()
            if sys.platform == "win32":
                import pythoncom
                from win32com.client import DispatchEx
            sample = np.arange(4096, dtype=np.uint16).reshape(64, 64)
            sample.setflags(write=False)
            options = dict(dv.DEFAULT_SETTINGS, _vision_cache=clean.FrameCache())
            for mode in (clean.MAX, *clean.CLEAN):
                result = render_filtered(mode, 100, sample, "MONOCHROME1",
                                         dv.robust_limits(sample), options, None)
                if result.shape != sample.shape or result.dtype != np.uint8 or not np.ptp(result):
                    raise RuntimeError(f"VISION CLEAN PRO startup failed for {mode}")
            a, b = VisionPreview.preview_pair(sample, "MONOCHROME1")
            ai_frame = VisionPreview.ai_vision(sample, "MONOCHROME1", a)
            hybrid = render_filtered(
                HYBRID,
                65,
                sample,
                "MONOCHROME1",
                dv.robust_limits(sample),
                dict(dv.DEFAULT_SETTINGS),
                None,
            )
            if (
                SmartWeld.locate(np.zeros_like(sample), "MONOCHROME1", smart_overview)[
                    0
                ]
                is not None
            ):
                raise RuntimeError("SMART WELD flat field check failed")
            if hybrid.shape != a.shape or hybrid.dtype != np.uint8:
                raise RuntimeError("HYBRID smoke test failed")
            if ai_frame.shape != a.shape or ai_frame.dtype != np.uint8:
                raise RuntimeError("AI VISION smoke test failed")
            if b.shape != a.shape or b.dtype != np.uint8 or not w.close():
                raise RuntimeError("VISION smoke test failed")
        return
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "RedUsersLab.Vision"
        )
    app = QApplication(sys.argv)
    install_icon(app)
    app.setApplicationName("RedUsersLab152Preview")
    app.setOrganizationName("DefectVisionNDT")
    app.setApplicationDisplayName("RedUsersLab")
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet(dv.STYLE)
    sys.excepthook = dv.exception_hook
    window = RedUsersLab153()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
