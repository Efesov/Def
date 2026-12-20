"""RedUsersLab 1.5.3 — raw GV profiles, region contrast and display filters."""

import csv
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
    QPainterPath,
    QPen,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
import DefectVision as dv
import RedUsersLab as archive
import DefectCards as cards

VERSION = dv.VERSION = archive.VERSION = cards.VERSION = "1.5.3"
FILTERS = ["Без усиления", "Локальный контраст", "Мелкие детали", "Снижение шума"]
COLORS = ("#47dfcf", "#ffbf69")
CENTER = Qt.AlignmentFlag.AlignCenter


def profile(raw, line):
    """Sample raw pixels using the same floor convention as the image cursor."""
    x, y, a, b = map(float, line)
    length = math.hypot(a - x, b - y)
    h, w = raw.shape
    if not (0 <= x < w and 0 <= a < w and 0 <= y < h and 0 <= b < h and length > 0):
        raise ValueError("Линия вне кадра или нулевой длины")
    n = math.ceil(length) + 1
    xs = np.floor(np.linspace(x, a, n)).astype(np.intp)
    ys = np.floor(np.linspace(y, b, n)).astype(np.intp)
    return np.linspace(0, length, n), xs, ys, raw[ys, xs].astype(np.float64)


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


def render_filtered(mode, strength, *args):
    return enhance(dv.process_image(*args), mode, strength)


def number(v):
    return f"{v:.2f}".replace(".", ",") if v is not None else "—"


def export_profile(path, data, scale, frame, index):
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
                "GV",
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


class GVCanvas(cards.LineCanvas):
    regions = None
    marker = None
    picking = None
    cancelled = Signal()

    def mousePressEvent(self, event):
        if self.picking and event.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.image is None or not (self.regions or self.marker):
            return
        p = QPainter(self)
        try:
            t = QTransform()
            self.apply_transform(t)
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


class RedUsersLab153(cards.RedUsersLab152):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RedUsersLab 1.5.3 · CNR · Industrial Digital Radiography")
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
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        for obj in [
            self.selector,
            self.new_line,
            self.csv_button,
            self.copy_button,
            self.axis,
            self.summary,
        ]:
            row.addWidget(obj)
        row.setStretch(5, 1)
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
        self.strength.setValue(40)
        self.amount = QLabel("40 %")
        fl.addWidget(self.filter_mode)
        self.row(fl, QLabel("Сила"), self.strength, self.amount)
        self.reset_filter = self.button(
            "Отключить усиление", lambda: self.filter_mode.setCurrentIndex(0)
        )
        self.row(fl, self.reset_filter, self.button("Сравнение", self.toggle_compare))
        fl.addWidget(
            self.label(
                "Фильтр применяется после основной обработки только на текущей экспозиции. Для проверки удерживайте пробел с фокусом на снимке."
            )
        )
        fl.addStretch()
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

    def visibility(self, visible):
        self.gv_button.setChecked(visible)
        if not visible:
            self.cancel_pick()
        self.sync_gv()

    def cancel_pick(self):
        if self.view.picking:
            self.tool("pan")

    def tool(self, name):
        self.view.picking = None
        super().tool(name)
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

    def select_file(self, *args):
        self.cancel_pick()
        super().select_file(*args)
        self.sync_gv()

    def select_frame(self, index):
        self.cancel_pick()
        super().select_frame(index)
        self.sync_gv()

    def update_measurements(self):
        super().update_measurements()
        self.sync_gv()

    def sync_gv(self):
        if not hasattr(self, "gv_button"):
            return
        fr = self.current_record()
        ready = self.raw is not None and fr is not None
        for widget in (self.side, self.new_line, self.selector):
            widget.setEnabled(ready)
        for control, value in (
            (self.filter_mode, fr.get("gv_filter", 0) if ready else 0),
            (self.strength, fr.get("gv_strength", 40) if ready else 40),
        ):
            control.blockSignals(True)
            if control is self.filter_mode:
                control.setCurrentIndex(value)
            else:
                control.setValue(value)
            control.blockSignals(False)
        self.amount.setText(f"{self.strength.value()} %")
        self.strength.setEnabled(self.filter_mode.currentIndex() > 0)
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
            data = profile(self.raw, self.selector.currentData())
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
            export_profile(dest, self.graph.data, self.graph.scale, self.index + 1, i)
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

    def filter_changed(self, *args):
        fr = self.current_record()
        if self.raw is None or fr is None:
            return
        fr["gv_filter"] = self.filter_mode.currentIndex()
        fr["gv_strength"] = self.strength.value()
        self.strength.setEnabled(bool(fr["gv_filter"]))
        self.amount.setText(f"{fr['gv_strength']} %")
        self.queue_render()

    def submit(self, function, arguments, success, failure=None, background=False):
        if function is dv.process_image:
            fr = self.current_record() or {}
            mode = fr.get("gv_filter", 0)
            strength = fr.get("gv_strength", 40)
            if mode in (1, 2, 3) and strength:
                arguments = (mode, strength, *arguments)
                function = render_filtered
        return super().submit(function, arguments, success, failure, background)

    def update_title(self):
        super().update_title()
        fr = self.current_record()
        if self.raw is not None and fr and not self.space_held:
            mode = fr.get("gv_filter", 0)
            strength = fr.get("gv_strength", 40)
            if mode in (1, 2, 3) and strength:
                self.title_label.setText(
                    self.title_label.text() + f"  ·  {FILTERS[mode]} {strength}%"
                )


def main():
    app = QApplication(sys.argv)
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
