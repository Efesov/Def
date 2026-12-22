"""RedUsersLab 1.5.5.4 · © Алексей Ефесов. Interactive weld bands and visual screening."""

import SmartPorosity as sp
import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QTransform, QPen, QColor
from PySide6.QtWidgets import (
    QPushButton,
    QSpinBox,
    QLabel,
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


def validated(result, shape):
    if not result:
        return None
    vertical, groups = arrays(result)
    h, w = shape[::-1] if vertical else shape
    if not 1 <= len(groups) <= 2:
        raise ValueError("Invalid group count")
    for x, y, r in groups:
        if (
            x.ndim != 1
            or len(x) < 2
            or x.shape != y.shape
            or not np.isfinite([x, y, r]).all()
            or np.any(np.diff(x) <= 0)
            or x[0] < 0
            or x[-1] > w
            or np.any(r <= 0)
            or np.any(r > h * 2)
            or np.any(y < 0)
            or np.any(y > h)
        ):
            raise ValueError("Invalid boundary")
    return vertical, groups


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
        return view.copy()
    # Transition lies entirely inside the contour. Outside is byte-identical.
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 3)
    alpha = np.minimum(distance / 6.0, 1.0)
    return np.rint(original + alpha * (view.astype(np.float32) - original)).astype(
        np.uint8
    )


def _compact(a, inside, sensitivity, suppress=True):
    # Estimate scatter separately from the smooth local background.
    low = cv2.GaussianBlur(a, (0, 0), 1.05)
    hp = np.abs(a - low)
    rough = cv2.blur(hp, (25, 25))
    noise = cv2.blur(np.minimum(hp, rough * 2.7), (25, 25)) * 1.42
    floor = max(float(np.median(noise[inside])) * 0.4, 1e-8)
    noise = np.maximum(noise, floor)
    cutoff = (5.4, 3.8, 3.3)[sensitivity]
    candidates = []
    for sigma in (1.05, 2.1, 3.8):
        core = low if sigma == 1.05 else cv2.GaussianBlur(a, (0, 0), sigma)
        response = core - cv2.GaussianBlur(a, (0, 0), sigma * 2.8)
        texture = cv2.blur(np.abs(response), (49, 49))
        contrast = np.maximum(noise, texture * (1.05 + sigma * 0.055))
        peaks = (response == cv2.dilate(response, np.ones((5, 5), np.uint8))) & inside
        radius = int(round(sigma * 3.4))
        peaks &= response > noise * cutoff * 0.42
        peaks[:radius] = peaks[-radius:] = False
        peaks[:, :radius] = peaks[:, -radius:] = False
        y, x = np.nonzero(peaks)
        if not len(y):
            continue
        # Compare the centre to 16 points, pairing opposite directions to reject ramps.
        ring = []
        for theta in np.arange(16) * np.pi / 8:
            ring.append(
                core[
                    y + round(radius * np.sin(theta)), x + round(radius * np.cos(theta))
                ]
            )
        diff = core[y, x] - np.stack(ring)
        pairs = (diff[:8] + diff[8:]) * 0.5
        denom = contrast[y, x]
        score = np.median(pairs, axis=0) / denom
        local = np.mean(diff > denom * 0.7, axis=0)
        valid = (
            (score > cutoff)
            & (local >= (0.875, 0.75, 0.75)[sensitivity])
            & (np.quantile(pairs, 0.25, axis=0) > denom * cutoff * 0.48)
        )
        # Reject locations whose curvature is concentrated in only one direction.
        xx = cv2.Sobel(core, cv2.CV_32F, 2, 0)[y, x]
        yy = cv2.Sobel(core, cv2.CV_32F, 0, 2)[y, x]
        xy = cv2.Sobel(core, cv2.CV_32F, 1, 1)[y, x]
        trace = -(xx + yy)
        valid &= np.hypot(xx - yy, 2 * xy) < (0.65, 0.82, 0.89)[sensitivity] * trace
        valid &= (
            np.min(pairs, axis=0)
            > np.median(pairs, axis=0) * (0.36, 0.22, 0.17)[sensitivity]
        )
        for j in np.flatnonzero(valid):
            candidates.append((float(score[j]), int(x[j]), int(y[j]), radius))
    selected = []
    for value, x, y, r in sorted(candidates, reverse=True):
        if any(
            (x - i) ** 2 + (y - j) ** 2 < max(10, r, s) ** 2
            and not sp.separated(low, x, y, i, j, noise)
            for i, j, s in selected
        ):
            continue
        if suppress and sp.ridge(a, x, y, sensitivity):
            continue
        selected.append((x, y, r))
        if len(selected) == 24:
            break
    return [(x - r, y - r, 2 * r + 1, 2 * r + 1) for x, y, r in selected]


def _linear(raw, photo, tracks, width, mode, sensitivity):
    # Straighten each projection separately. The centre is a proxy for the root.
    vertical, groups = arrays(tracks)
    src = raw.T if vertical else raw
    found = []
    for u, v, r in groups:
        start = max(0, int(np.ceil(u.min())))
        end = min(src.shape[1], int(u.max()) + 1)
        if end - start < 24:
            continue
        axis = np.arange(start, end, dtype=np.float32)
        centre = np.interp(axis, u, v).astype(np.float32)
        radius = np.interp(axis, u, r).astype(np.float32) * width
        half = min(384, int(np.median(radius)))
        if half < 10:
            continue
        offsets = np.arange(-half, half + 1, dtype=np.float32)[:, None] / half
        ys = centre + radius * offsets
        xs = np.broadcast_to(axis, ys.shape)
        if max(src.shape + ys.shape) >= 32767:
            raise ValueError("Кадр слишком велик для поиска линий")
        band = cv2.remap(
            src.astype(np.float32),
            xs,
            ys,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if photo == "MONOCHROME2":
            band = -band
        smooth = cv2.GaussianBlur(band, (0, 0), 3.2, sigmaY=1.25)
        gap = min(10, max(4, half // 8))
        high = smooth - np.roll(smooth, gap, axis=0)
        low = smooth - np.roll(smooth, -gap, axis=0)
        # Both flanks must support the ridge. A single step is insufficient.
        response = np.minimum(high, low)
        if mode == 3:
            response = np.maximum(response, np.minimum(-high, -low))
        sigma = cv2.blur(np.abs(band - smooth), (31, 17))
        noise = max(1e-7, float(np.median(sigma)) * 0.65)
        score = response / np.maximum(sigma, noise)
        zone = (np.abs(offsets) >= 0.43) if mode == 2 else (np.abs(offsets) <= 0.43)
        valid = zone & (ys >= gap + 1) & (ys < src.shape[0] - gap - 1)
        valid[: gap + 1] = valid[-gap - 1 :] = False
        binary = (valid & (score > (2.4, 1.65, 1.15)[sensitivity])).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        for i in range(1, n):
            x, y, w, h, size = stats[i].tolist()
            if w < (22, 14, 10)[sensitivity] or w < h * 2.35 or size < 1.6 * w:
                continue
            local = np.s_[y : y + h, x : x + w]
            use = labels[local] == i
            yy = ys[local][use]
            top = int(yy.min())
            box = (start + x, top, w, int(yy.max()) - top + 1)
            if vertical:
                box = (box[1], box[0], box[3], box[2])
            weight = float(np.median(score[local][use])) * np.sqrt(w)
            found.append((weight, box))
    selected = []
    for _, box in sorted(found, reverse=True):
        x, y, w, h = box
        if any(
            abs(x + w / 2 - i - a / 2) < (w + a) * 0.28
            and abs(y + h / 2 - j - b / 2) < (h + b) * 0.28
            for i, j, a, b in selected
        ):
            continue
        selected.append(box)
        if len(selected) == 24:
            break
    return selected


def screen(raw, photo, tracks, width, mode, sensitivity=1, suppress=True):
    """Visual candidates only. Coordinates and filter scales are in source pixels."""
    if not tracks or not mode:
        return []
    if mode in (2, 3):
        return _linear(raw, photo, tracks, width, mode, sensitivity)
    if mode != 1:
        raise ValueError("Неизвестный режим поиска")
    area = mask(raw.shape, tracks, width)
    x, y, w, h = cv2.boundingRect(area)
    if not w or not h:
        return []
    x0 = max(0, x - 52)
    y0 = max(0, y - 52)
    sl = np.s_[y0 : y + h + 52, x0 : x + w + 52]
    inside = cv2.distanceTransform(area[sl], cv2.DIST_L2, 3) > (9, 6, 3)[sensitivity]
    if not inside.any():
        return []
    a = raw[sl].astype(np.float32)
    if photo == "MONOCHROME2":
        a = -a
    return [
        (x0 + x, y0 + y, w, h)
        for x, y, w, h in _compact(a, inside, sensitivity, suppress)
    ]


def handles(tracks, width, shape=None):
    vertical, groups = tracks
    for j, (u, v, r) in enumerate(groups):
        for i in np.linspace(0, len(u) - 1, min(13, len(u))).round().astype(int):
            for side in (-1, 1):
                x, y = u[i], v[i] + side * r[i] * width
                if shape:
                    y = np.clip(y, 0, shape[1 if vertical else 0] - 1)
                yield j, i, side, QPointF(y, x) if vertical else QPointF(x, y)


class Editable:
    editing = False
    drag_band = None
    suggestions = ()
    mark_kind = 0

    pore_groups = ()

    def draw_groups(self, p, t):
        if self.mark_kind != 1 or self.weld_hidden or self.editing:
            return
        from PySide6.QtCore import QRectF

        p.save()
        p.setBrush(Qt.NoBrush)
        for tag, boxes in self.pore_groups:
            if len(boxes) < 3:
                continue
            rect = QRectF()
            for box in boxes:
                rect = rect.united(t.mapRect(QRectF(*box)))
            rect = rect.adjusted(-11, -11, 11, 11)
            ink = QColor("#ffc04d" if tag == "Ab" else "#ff82cc")
            p.setPen(QPen(ink, 1.5, Qt.DashLine))
            p.drawRoundedRect(rect, 6, 6)
            label = QRectF(rect.left(), rect.top() - 20, 76, 19)
            p.fillRect(label, QColor("#101823"))
            p.setPen(ink)
            p.drawText(label, Qt.AlignCenter, f"{tag}? · {len(boxes)}")
        p.restore()

    def extras(self, p, t):
        if self.weld_hidden or not self.weld_tracks:
            return
        self.draw_groups(p, t)
        p.save()
        if self.editing:
            p.setBrush(QColor("#f8fbff"))
            p.setPen(QPen(QColor("#006462"), 1.8))
            for _, _, _, pt in handles(
                self.weld_tracks,
                self.weld_width,
                (self.image.height(), self.image.width()),
            ):
                p.drawEllipse(t.map(pt), 5.0, 5.0)
        else:
            for x, y, w, h in self.suggestions:
                if self.mark_kind in (2, 3):
                    from PySide6.QtCore import QRectF

                    box = t.mapRect(QRectF(x, y, w, h)).adjusted(-4, -4, 4, 4)
                    ink = "#ffbf52" if self.mark_kind == 2 else "#a5baff"
                    for color, size in [("#1c1720", 3.0), (ink, 1.55)]:
                        p.setPen(QPen(QColor(color), size))
                        p.drawRoundedRect(box, 3.0, 3.0)
                    continue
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
            for j, i, s, point in handles(
                self.weld_tracks,
                self.weld_width,
                (self.image.height(), self.image.width()),
            )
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
        lo = np.clip(v - r * self.weld_width, 0, h - 1)
        hi = np.clip(v + r * self.weld_width, 0, h - 1)
        influence = np.maximum(
            0, 1 - np.abs(np.arange(len(u)) - i) * min(12, len(u) - 1) / (len(u) - 1)
        )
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
        self.weld_warning = ""
        row = QHBoxLayout()
        row.addWidget(QLabel("Запас с каждой стороны"))
        self.margin_band = QSpinBox()
        self.margin_band.setRange(0, 30)
        self.margin_band.setSingleStep(5)
        self.margin_band.setSuffix(" %")
        self.margin_band.setToolTip(
            "Доля ширины полосы (поперёк шва). При 15 % общая ширина 130 %."
        )
        self.margin_band.valueChanged.connect(self.margin_changed)
        row.addWidget(self.margin_band)
        panel.addLayout(row)
        self.confirm_band = QCheckBox("Контур проверен на этом кадре")
        self.confirm_band.toggled.connect(self.guard_band)
        panel.addWidget(self.confirm_band)
        self.inside_only = QCheckBox("Обработка только внутри шва")
        self.inside_only.toggled.connect(self.render_band)
        panel.addWidget(self.inside_only)
        self.screen_mode = QComboBox()
        self.screen_mode.addItems(
            [
                "Поиск выключен",
                "SMART POROSITY · поры",
                "Подрезы · вдоль кромок",
                "Корень · центральная зона",
            ]
        )
        self.screen_mode.setToolTip(
            "Пробный поиск по форме и яркости. До 24 ориентиров. Возможны пропуски и ложные срабатывания."
        )
        self.screen_mode.currentIndexChanged.connect(self.find_hints)
        panel.addWidget(self.screen_mode)
        self.sensitivity_mode = QComboBox()
        self.sensitivity_mode.addItems(
            ["Строгий отбор", "Стандартный отбор", "Расширенный поиск"]
        )
        self.sensitivity_mode.setCurrentIndex(1)
        self.sensitivity_mode.setToolTip(
            "Строгий режим может пропускать слабые сигналы. Расширенный включает больше помех. Ширина контура влияет на поиск."
        )
        self.sensitivity_mode.currentIndexChanged.connect(self.find_hints)
        self.sensitivity_mode.hide()
        panel.addWidget(self.sensitivity_mode)
        self.suppress_lines = QCheckBox("Отсекать точки на линиях")
        self.suppress_lines.setChecked(True)
        self.suppress_lines.hide()
        self.suppress_lines.toggled.connect(self.find_hints)
        panel.addWidget(self.suppress_lines)
        self.scale.valueChanged.connect(self.regroup)
        self.hint_label = self.label("")
        self.hint_label.setStyleSheet("color:#ffb1d9")
        panel.addWidget(self.hint_label)
        self.options.hide()
        layout.insertWidget(8, self.options)

    def margin_changed(self, value):
        if self.view.weld_tracks and self.raw is not None:
            self.current_record()["weld_margin"] = value
        self.change_band(self.band_width.value())

    def restrict_band(self):
        return bool(
            self.weld_button.isChecked()
            and self.inside_only.isChecked()
            and self.confirm_band.isChecked()
            and self.view.weld_tracks
            and not self.edit_band.isChecked()
        )

    def guard_band(self, *args):
        has = bool(self.view.weld_tracks)
        ready = has and not self.edit_band.isChecked()
        self.confirm_band.setEnabled(ready)
        allowed = ready and self.confirm_band.isChecked()
        self.inside_only.setEnabled(allowed)
        if not allowed:
            self.inside_only.setChecked(False)
        self.view.band_uncertain = bool(self.weld_warning and not allowed)
        self.view.update()
        if has:
            status = self.weld_warning or "Проверьте границы."
            if not allowed:
                status += " Обработка всего кадра."
            else:
                status = "Контур проверен пользователем."
            self.weld_note.setText(status)

    def edit_mode(self, active):
        if active:
            self.confirm_band.setChecked(False)
        if active:
            self.tool("pan")
            self.view.setFocus()
        elif self.view.drag_band:
            self.view.weld_tracks = self.view.drag_band[-1]
            self.view.drag_band = None
        self.view.editing = active
        self.view.update()
        self.guard_band()
        if active:
            self.weld_note.setText("Тяни точки. Крайние меняют и длину.")

    def render_band(self, *args):
        if self.raw is not None:
            self.queue_render()

    def save_shape(self, old):
        self.edits.append(self.current_record().get("manual_weld"))
        self.edits = self.edits[-30:]
        self.undo_band.setEnabled(True)
        self.current_record()["manual_weld"] = pack(self.view.weld_tracks)
        self.current_record()["weld_margin"] = self.margin_band.value()
        self.weld_warning = "Ручной контур."
        self.mark_dirty()
        self.changed_shape()

    def undo_shape(self):
        if not self.edits:
            return
        self.edit_band.setChecked(False)
        prior = self.edits.pop()
        self.undo_band.setEnabled(bool(self.edits))
        if not prior:
            self.current_record().pop("manual_weld", None)
            self.mark_dirty()
            self.search_weld()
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
        fr.pop("weld_margin", None)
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
        self.confirm_band.setChecked(False)
        self.guard_band()
        self.view.update()
        if self.inside_only.isChecked():
            self.render_band()
        self.find_hints()

    def regroup(self, *args):
        v = self.view
        v.pore_groups = ()
        if v.mark_kind == 1 and v.suggestions:
            step = self.scale.value()
            v.pore_groups = sp.groups(v.suggestions, step)
            unit = "4 мм" if step else "34 px · без калибровки"
            self.hint_label.setText(
                f"Точек {len(v.suggestions)}/24 · соседство {unit}. Группы условны."
            )
            v.update()
            if hasattr(self, "review"):
                self.review.sync()

    def find_hints(self, *args):
        self.hint_key += 1
        key = self.hint_key
        if self.hint_job:
            self.hint_job.cancel()
        self.view.suggestions = []
        self.view.pore_groups = ()
        self.view.update()
        self.hint_label.hide()
        mode = self.screen_mode.currentIndex()
        self.sensitivity_mode.setVisible(bool(mode and self.view.weld_tracks))
        self.view.mark_kind = mode
        self.suppress_lines.setVisible(mode == 1 and bool(self.view.weld_tracks))
        if hasattr(self, "review"):
            self.review.sync()
        if not mode or self.raw is None or not self.view.weld_tracks:
            return
        self.hint_label.setText("Поиск по исходным GV…")
        self.hint_label.show()
        if hasattr(self, "review"):
            self.review.sync()

        def finish(results):
            if key != self.hint_key:
                return
            self.view.suggestions = results
            self.view.update()
            info = [
                "",
                "Округлые тёмные участки",
                "Тёмные линии у краёв зоны",
                "Ось полосы условна",
            ][mode]
            self.hint_label.setText(
                f"{info} · {len(results)} из макс. 24. Сверьте вручную."
            )

            self.regroup()
            if hasattr(self, "review"):
                self.review.sync()

        def failed(msg):
            if key == self.hint_key:
                self.hint_label.setText(msg)
                if hasattr(self, "review"):
                    self.review.sync()

        self.hint_job = self.submit(
            screen,
            (
                self.raw,
                self.frames[self.index]["photo"],
                self.view.weld_tracks,
                self.view.weld_width,
                mode,
                self.sensitivity_mode.currentIndex(),
                self.suppress_lines.isChecked(),
            ),
            finish,
            failed,
            background=True,
        )
