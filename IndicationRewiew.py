"""Local candidate review for RedUsersLab 1.5.3.7 · © Алексей Ефесов."""

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QMenu,
    QScrollArea,
    QFileDialog,
    QProgressBar,
)
import DefectVision as dv

VERSION = "1.5.3.7"
FIELDS = ("", "round", "edge", "centre")
PALETTE = {"pending": "#ffb960", "positive": "#50e5b3", "negative": "#ff818b"}
STATUS = {"pending": "На проверке", "positive": "Подтверждено", "negative": "Отклонено"}
KEY = "indication_reviews_v1"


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
        scope="Reviewed candidate boxes only. Negative rejects this proposal only. Other pixels are unlabeled.",
        exposures=frames,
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
        for entry in record.get(KEY, {}).values():
            if entry["status"] in ("positive", "negative"):
                rows.append(dict(entry, exposure=i))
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
        self.note = w.label(
            "ЛКМ — выбор, ПКМ — решение. Класс выберите до подтверждения. Отказ касается только подсказки. Удерживайте пробел на снимке для сверки."
        )
        self.note.setStyleSheet("color:#97abc1;font-size:12px")
        col.addWidget(self.note)
        col.addStretch()
        self.output = w.button("Экспорт разметки DCM  ·  JSON", self.export)
        col.addWidget(self.output)
        self.sync()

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
        self.idx = -1
        self.items = []
        self.token = None
        v.update()
        if not self.active:
            return
        mode = v.mark_kind
        if w.raw is not None and w.current_record() is not None and mode:
            self.token = (w.frame_token, w.hint_key)
            h, b = w.raw.shape
            for x, y, dx, dy in v.suggestions:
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
                if entry["mode"] == FIELDS[mode] and k not in known:
                    self.items.append((k, entry["bbox"]))
        self.select(0)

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
            self.preview.setText(msg or "Нет подсказок в этой зоне")
            return
        k, box = self.items[self.idx]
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
        prev = fr.get(KEY, {})
        rows = prev.copy()
        if status == "pending":
            rows.pop(key, None)
        else:
            rows[key] = dict(
                mode=FIELDS[self.v.mark_kind],
                bbox=box,
                status=status,
                class_code=self.klass.currentData() if status == "positive" else None,
                updated=datetime.now(timezone.utc).isoformat(),
                version=VERSION,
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
        for i, (k, box) in enumerate(self.items):
            r = self.geometry(t, box)
            pt = r.center()
            s = self.status(k)
            color = PALETTE[s]
            radius = max(7.0, max(r.width(), r.height()) * 0.5 + 3)
            for ink, width in [("#101721", 3.6), (color, 1.8)]:
                p.setPen(QPen(QColor(ink), width))
                if self.v.mark_kind == 1:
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
                for title, s in [
                    ("✓   Подтвердить", "positive"),
                    ("×   Отклонить подсказку", "negative"),
                    ("Снять решение", "pending"),
                ]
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
        if not rows:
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
                f"Экспортировано решений: {n}. Снимки в JSON не входят."
            ),
            w.error,
            background=True,
        )
