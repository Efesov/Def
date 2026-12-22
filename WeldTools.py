"""RedUsersLab 1.5.3.4 · © Алексей Ефесов. Interactive weld bands and visual screening."""

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QTransform, QPen, QColor
from PySide6.QtWidgets import (
    QPushButton,
    QComboBox,
    QCheckBox,
    QHBoxLayout,
    QWidget,
    QVBoxLayout,
)


def arrays(result):
    if not result:
        return None
    vertical, tracks = result
    return bool(vertical), [
        (
            np.asarray(x, float),
            np.asarray(y, float),
            np.broadcast_to(r, np.shape(y)).astype(float),
        )
        for x, y, r in tracks
    ]


def pack(result):
    vertical, tracks = arrays(result)
    return [vertical, [[v.tolist() for v in group] for group in tracks]]


def mask(shape, tracks, width):
    canvas = np.zeros(shape, np.uint8)
    if tracks:
        vertical, groups = arrays(tracks)
        for x, y, r in groups:
            u = np.r_[x, x[::-1]]
            v = np.r_[y - r * width, (y + r * width)[::-1]]
            points = np.column_stack((v, u) if vertical else (u, v))
            cv2.fillPoly(canvas, [np.rint(points).astype(np.int32)], 255)
    return canvas


def local_image(view, original, tracks, width):
    region = mask(original.shape, tracks, width)
    if not region.any():
        return original.copy()
    # Transition lies entirely inside the contour. Outside is byte-identical.
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 3)
    alpha = np.minimum(distance / 6.0, 1.0)
    return np.rint(original + alpha * (view.astype(np.float32) - original)).astype(
        np.uint8
    )


def screen(raw, photo, tracks, width, mode):
    """Geometric candidates from raw intensities. No acceptance or class decision."""
    area = mask(raw.shape, tracks, width)
    if not area.any() or not mode:
        return []
    inside = cv2.erode(area, np.ones((5, 5), np.uint8))
    # Limit temporary arrays to the bounding box plus a context margin.
    x, y, w, h = cv2.boundingRect(area)
    x0 = max(0, x - 40)
    y0 = max(0, y - 40)
    sl = np.s_[y0 : y + h + 40, x0 : x + w + 40]
    a = raw[sl].astype(np.float32)
    if photo == "MONOCHROME2":
        a = -a
    if mode == 3:
        a = -a
    soft = cv2.GaussianBlur(a, (0, 0), 1.1)
    residual = soft - cv2.GaussianBlur(soft, (0, 0), 6 if mode == 2 else 4)
    signal = np.abs(residual)
    spread = cv2.blur(signal, (41, 41))
    floor = (
        max(1e-8, float(np.median(spread[inside[sl] > 0])) * 0.45)
        if inside[sl].any()
        else 1e-8
    )
    score = residual / np.maximum(spread, floor)
    blobs = ((score > (2.0 if mode == 2 else 2.85)) & (inside[sl] > 0)).astype(np.uint8)
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        size = cv2.contourArea(contour)
        if not 4 <= size <= 2200:
            continue
        (_, _), (p, q), _ = cv2.minAreaRect(contour)
        short, long = sorted((p, q))
        if short < 1:
            continue
        if mode == 2:
            if long < 14 or long < 3 * short:
                continue
        elif long > 38 or long > 2.65 * short or size < 0.38 * long * short:
            continue
        l, t, b, d = cv2.boundingRect(contour)
        peak = float(score[t : t + d, l : l + b].max())
        results.append((peak * min(size, 65) ** 0.4, (x0 + l, y0 + t, b, d)))
    return [rect for _, rect in sorted(results, reverse=True)[:24]]


def handles(tracks, width):
    vertical, groups = tracks
    for j, (u, v, r) in enumerate(groups):
        for i in np.linspace(0, len(u) - 1, 7).round().astype(int):
            for side in (-1, 1):
                x, y = u[i], v[i] + side * r[i] * width
                yield j, i, side, QPointF(y, x) if vertical else QPointF(x, y)


class Editable:
    editing = False
    drag_band = None
    suggestions = ()

    def extras(self, p, t):
        if self.weld_hidden or not self.weld_tracks:
            return
        p.save()
        if self.editing:
            p.setBrush(QColor("#f8fbff"))
            p.setPen(QPen(QColor("#006462"), 1.8))
            for _, _, _, pt in handles(self.weld_tracks, self.weld_width):
                p.drawEllipse(t.map(pt), 5.0, 5.0)
        else:
            for x, y, w, h in self.suggestions:
                pt = t.map(QPointF(x + w / 2, y + h / 2))
                radius = max(8.0, np.hypot(w, h) * self.zoom * 0.5 + 4)
                for color, size in [("#271023", 3.0), ("#ff85d1", 1.65)]:
                    p.setPen(QPen(QColor(color), size))
                    p.drawEllipse(pt, radius, radius)
        p.restore()

    def grab_band(self, event):
        if not self.editing or not self.weld_tracks or self.weld_hidden:
            return False
        if event.button() == Qt.MouseButton.RightButton:
            if self.drag_band:
                self.weld_tracks = self.drag_band[-1]
                self.drag_band = None
                self.update()
            return True
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        t = QTransform()
        self.apply_transform(t)
        options = [
            ((t.map(point) - event.position()).manhattanLength(), j, i, s)
            for j, i, s, point in handles(self.weld_tracks, self.weld_width)
        ]
        distance, j, i, side = min(options)
        if distance > 15:
            return False
        self.drag_band = (j, i, side, self.map_raw(event.position()), self.weld_tracks)
        return True

    def mouseMoveEvent(self, event):
        if not self.drag_band:
            return super().mouseMoveEvent(event)
        j, i, side, pt, original = self.drag_band
        vertical, groups = original
        delta = self.map_raw(event.position()) - pt
        du, dv = (delta.y(), delta.x()) if vertical else (delta.x(), delta.y())
        w, h = self.image.width(), self.image.height()
        if vertical:
            w, h = h, w
        u, v, r = groups[j]
        lo = v - r * self.weld_width
        hi = v + r * self.weld_width
        influence = np.maximum(0, 1 - np.abs(np.arange(len(u)) - i) * 6 / (len(u) - 1))
        if side < 0:
            lo = np.minimum(hi - 4, np.maximum(0, lo + dv * influence))
        else:
            hi = np.maximum(lo + 4, np.minimum(h - 1, hi + dv * influence))
        if i in (0, len(u) - 1):
            start = np.clip(u[0] + du, 0, u[-1] - 8) if i == 0 else u[0]
            end = np.clip(u[-1] + du, u[0] + 8, w - 1) if i else u[-1]
            u = np.linspace(start, end, len(u))
        out = list(groups)
        out[j] = (u, (lo + hi) * 0.5, (hi - lo) / 2 / self.weld_width)
        self.weld_tracks = (vertical, out)
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag_band and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            original = self.drag_band[-1]
            self.drag_band = None
            self.commit_band(original)
            return
        super().mouseReleaseEvent(event)


class Workbench:
    def setup_bands(self, layout):
        self.view.commit_band = self.save_shape
        self.edits = []
        self.hint_key = 0
        self.hint_job = None
        self.options = QWidget()
        panel = QVBoxLayout(self.options)
        panel.setContentsMargins(0, 0, 0, 2)
        tools = QHBoxLayout()
        self.edit_band = QPushButton("Править")
        self.edit_band.setCheckable(True)
        self.edit_band.toggled.connect(self.edit_mode)
        self.undo_band = self.button("Назад", self.undo_shape)
        self.restore_band = self.button("Сброс", self.clear_shape)
        self.restore_band.setToolTip("Вернуть автоматические границы текущего кадра")
        for b in (self.edit_band, self.undo_band, self.restore_band):
            tools.addWidget(b)
        panel.addLayout(tools)
        self.inside_only = QCheckBox("Обработка только внутри шва")
        self.inside_only.toggled.connect(self.render_band)
        panel.addWidget(self.inside_only)
        self.screen_mode = QComboBox()
        self.screen_mode.addItems(
            [
                "Поиск выключен",
                "Поры · тёмные точки",
                "Подрезы · тёмные линии",
                "Включения · светлые точки",
            ]
        )
        self.screen_mode.setToolTip(
            "Пробный поиск по форме и яркости. До 24 ориентиров. Возможны пропуски и ложные срабатывания."
        )
        self.screen_mode.currentIndexChanged.connect(self.find_hints)
        panel.addWidget(self.screen_mode)
        self.hint_label = self.label("")
        self.hint_label.setStyleSheet("color:#ffb1d9")
        panel.addWidget(self.hint_label)
        self.options.hide()
        layout.insertWidget(8, self.options)

    def edit_mode(self, active):
        if active:
            self.tool("pan")
            self.view.setFocus()
        elif self.view.drag_band:
            self.view.weld_tracks = self.view.drag_band[-1]
            self.view.drag_band = None
        self.view.editing = active
        self.view.update()
        if active:
            self.weld_note.setText("Тяни точки. Крайние меняют и длину.")
        elif self.view.weld_tracks:
            self.weld_note.setText("Проверьте контуры")

    def render_band(self, *args):
        if self.raw is not None:
            self.queue_render()

    def save_shape(self, old):
        self.edits.append(pack(old) if old else None)
        self.edits = self.edits[-30:]
        self.undo_band.setEnabled(True)
        self.current_record()["manual_weld"] = pack(self.view.weld_tracks)
        self.mark_dirty()
        self.changed_shape()

    def undo_shape(self):
        if not self.edits:
            return
        self.edit_band.setChecked(False)
        prior = self.edits.pop()
        self.undo_band.setEnabled(bool(self.edits))
        if not prior:
            self.clear_shape()
            return
        self.current_record()["manual_weld"] = prior
        self.view.weld_tracks = arrays(prior)
        self.mark_dirty()
        self.changed_shape()

    def clear_shape(self):
        fr = self.current_record()
        if fr is None:
            return
        fr.pop("manual_weld", None)
        fr.pop("weld_pct", None)
        self.mark_dirty()
        self.search_weld()

    def use_box(self):
        fr = self.current_record()
        if not fr or self.raw is None:
            return
        if not fr.get("roi"):
            self.info_message(
                "Выделите прямоугольник инструментом ROI и повторите команду."
            )
            return
        x, y, a, b = fr["roi"]
        vertical = b - y > a - x
        if vertical:
            x, y, a, b = y, x, b, a
        if min(a - x, b - y) < 10:
            self.info_message("Нужна область не менее 10 × 10 пикселей.")
            return
        self.weld_generation += 1
        self.edit_band.setChecked(False)
        old = self.view.weld_tracks
        r = (b - y) / 2 / self.view.weld_width
        self.view.weld_tracks = arrays(
            (vertical, [(np.linspace(x, a, 61), np.full(61, (y + b) / 2), r)])
        )
        self.save_shape(old)
        self.ready_shape()
        self.edit_band.setChecked(True)

    def ready_shape(self):
        has = bool(self.view.weld_tracks)
        for obj in [
            self.band_width,
            self.jump_weld,
            self.edit_band,
            self.inside_only,
            self.screen_mode,
        ]:
            obj.setEnabled(has)
        self.undo_band.setEnabled(bool(self.edits))
        self.options.show()
        self.changed_shape()

    def changed_shape(self):
        self.view.update()
        if self.inside_only.isChecked():
            self.render_band()
        self.find_hints()

    def find_hints(self, *args):
        self.hint_key += 1
        key = self.hint_key
        if self.hint_job:
            self.hint_job.cancel()
        self.view.suggestions = []
        self.view.update()
        self.hint_label.hide()
        mode = self.screen_mode.currentIndex()
        if not mode or self.raw is None or not self.view.weld_tracks:
            return
        self.hint_label.setText("Поиск по исходным GV…")
        self.hint_label.show()

        def finish(results):
            if key != self.hint_key:
                return
            self.view.suggestions = results
            self.view.update()
            self.hint_label.setText(f"Ориентиров: {len(results)} · требуется проверка")

        def failed(msg):
            if key == self.hint_key:
                self.hint_label.setText(msg)

        self.hint_job = self.submit(
            screen,
            (
                self.raw,
                self.frames[self.index]["photo"],
                self.view.weld_tracks,
                self.view.weld_width,
                mode,
            ),
            finish,
            failed,
            background=True,
        )
