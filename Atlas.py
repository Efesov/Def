"""RedUsersLab 1.5.4.8 · © Алексей Ефесов. Offline archive tools."""

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import threading
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QPainter, QColor, QPixmap, QPen
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QScrollArea,
    QWidget,
    QCheckBox,
    QFileDialog,
    QProgressBar,
    QMessageBox,
    QListWidget,
)
import DefectVision as dv
import DefectCards
import VisionPreview

VERSION = "1.5.4.8"
ACCENT = "#60e1c0"
STYLE = """
QDialog {background:#0d141e}
QLabel#title {font-size:21px;font-weight:bold;color:#edf4fd}
QLabel#hint {color:#99b2ca}
QLabel#stat {font-size:16px;background:#172537;color:#71e4ca;border-radius:6px;padding:12px}
QPushButton#primary {background:#176859;border:1px solid #278573;color:#fff;font-weight:bold}
QPushButton:hover {border-color:#5ce2bf}
QProgressBar {background:#233248;border:none;border-radius:4px}
QProgressBar::chunk {background:#49d6ba;border-radius:4px}
"""


def label(text, name="hint"):
    v = QLabel(str(text))
    v.setObjectName(name)
    v.setTextFormat(Qt.PlainText)
    return v


def line(parent, *widgets):
    lay = QHBoxLayout()
    for v in widgets:
        if v is None:
            lay.addStretch()
        else:
            lay.addWidget(v)
    parent.addLayout(lay)
    return lay


def button(text, fn, primary=False):
    v = QPushButton(text)
    if primary:
        v.setObjectName("primary")
    v.clicked.connect(lambda checked=False: fn())
    return v


def unique(rows):
    out = {}
    for r in rows:
        if r["exposure"]:
            out.setdefault(
                (r["path"], r["exposure"]), dict(r, box=None, key="", mode="", code="")
            )
    return sorted(out.values(), key=lambda r: (r["name"], r["exposure"]))


def view(raw, photo, vision=False):
    if vision and raw.size <= 8000000:
        return VisionPreview.preview_pair(raw, photo)[1]
    if vision:
        raise ValueError("Для VISION здесь предел 8 Мп. Выберите GV.")
    limits = dv.robust_limits(raw)
    small = cv2.resize(
        raw.astype(np.float32),
        (
            min(raw.shape[1], 1080),
            max(1, round(raw.shape[0] * min(1, 1080 / raw.shape[1]))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    return dv.display8(dv.normalize_raw(small, photo, limits))


def render(r, vision, flip, width=680, height=300):
    from AICenter import get_frame, crop_bounds

    raw, f = get_frame(r)
    if r["box"]:
        x, y, a, b = crop_bounds(r["box"], raw.shape)
        raw = raw[y:b, x:a]
    img = view(raw, f["photo"], vision)
    if flip:
        img = img[::-1]
    factor = min(width / img.shape[1], height / img.shape[0])
    return cv2.resize(
        img,
        (max(1, round(img.shape[1] * factor)), max(1, round(img.shape[0] * factor))),
        interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST,
    )


def intervals(rows):
    """Keep distinct journal, card and projected sources. Never extrapolate."""
    events = []
    seen = set()
    rulers = {}
    raw = rows[0].get("journal", "")
    for m in re.finditer(r"\(\s*(\d+)\s*[-–—]\s*(\d+)\s*\)([^()]*)", raw):
        x, y = int(m[1]), int(m[2])
        if 0 <= x < y:
            events.append((x, y, "РК · U", m[3].strip(" ;\n"), None))
    for r in rows:
        i = r["exposure"]
        if not i:
            continue
        ruler = r.get("ruler")
        if ruler and r.get("ruler_present"):
            try:
                lo, hi = DefectCards.project(ruler, ruler["line"])
                if 0 <= lo < hi:
                    rulers[i] = (lo, hi, r)
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        if i not in seen:
            seen.add(i)
            for card in r.get("cards", []):
                try:
                    x, y = card["interval"]
                    if not card.get("location") and 0 <= x < y:
                        events.append(
                            (
                                x,
                                y,
                                "Карточка",
                                DefectCards.fragment(card).split(")", 1)[1].strip(";"),
                                r,
                            )
                        )
                except (KeyError, TypeError, IndexError, ValueError):
                    pass
        if r["status"] == "positive" and i in rulers:
            x, y, a, b = r["box"]
            try:
                vals = [
                    DefectCards.project(ruler, pt)[0]
                    for pt in ([x, y, x, y], [a, b, a, b], [x, b, x, b], [a, y, a, y])
                ]
                events.append(
                    (min(vals), max(vals), "Проекция", r["code"] or "Без класса", r)
                )
            except ValueError:
                pass
    return sorted(events, key=lambda e: e[0]), rulers


class Plot(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumHeight(155)

    def paintEvent(self, event):
        d = self.owner
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111e2c"))
        p.setRenderHint(QPainter.Antialiasing)
        span = max([e[1] for e in d.events] + [1])
        step = max(1, 10 ** math.floor(math.log10(span / 6)))
        step *= next(n for n in (1, 2, 5, 10) if n * step >= span / 10)
        end = math.ceil(span / step) * step
        dx = (self.width() - 80) / end
        for n in range(0, end + 1, step):
            pos = int(32 + n * dx)
            p.setPen(QColor("#2d4051"))
            p.drawLine(pos, 18, pos, 117)
            p.setPen(QColor("#adbed1"))
            p.drawText(pos - 13, 139, str(n))
        for i, (x, y, src, txt, r) in enumerate(d.events):
            col = ACCENT if src != "РК · U" else "#ff9f87" if ">" in txt else "#81b8fb"
            pos = 32 + x * dx
            bar = QRectF(pos, 23 + (i % 3) * 30, max(4, (y - x) * dx), 16)
            p.setPen(QPen(QColor("white"), 2) if i == d.list.currentRow() else Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(bar, 3, 3)
            p.setPen(QColor("#eaf5ff"))
            p.drawText(int(bar.right() + 4), int(bar.bottom() - 2), str(i + 1))
        p.end()

    def mousePressEvent(self, event):
        if not self.owner.events:
            return
        entries = self.owner.events
        span = max([e[1] for e in entries] + [1])
        step = max(1, 10 ** math.floor(math.log10(span / 6)))
        step *= next(n for n in (1, 2, 5, 10) if n * step >= span / 10)
        dx = (self.width() - 80) / (math.ceil(span / step) * step)
        for i, (x, y, *_) in enumerate(entries):
            if QRectF(
                30 + x * dx, 20 + (i % 3) * 30, max(4, (y - x) * dx) + 6, 22
            ).contains(event.position()):
                self.owner.list.setCurrentRow(i)
                break


class Page(QDialog):
    def __init__(self, c, title):
        super().__init__(c)
        self.c = c
        self.w = c.w
        self.setStyleSheet(STYLE)
        self.setWindowTitle("RedUsersLab AI   /   " + title)
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(18, 16, 18, 16)
        self.root.setSpacing(11)
        self.header = line(
            self.root,
            label(title, "title"),
            None,
            label("RedUsersLab  AI    /    " + VERSION),
        )
        self.target = None
        self.stop = threading.Event()
        self.finished.connect(lambda *_: self.stop.set())

    def jump(self, r):
        try:
            dv.verify_source(r["path"], r["stamp"])
        except Exception as e:
            QMessageBox.warning(self, "DCM", str(e))
            return
        self.target = r
        self.accept()


class Map(Page):
    def __init__(self, c, r):
        super().__init__(c, "Карта шва")
        self.resize(1110, 730)
        self.rows = unique([v for v in c.rows if v["path"] == r["path"]])
        self.events, self.rulers = intervals(
            [v for v in c.rows if v["path"] == r["path"]]
        )
        self.root.addWidget(
            label(
                f"{r['name']}    /    {r['line']}    {r['joint']}       •       {len(self.rows)} эксп.       •       {len(self.events)} записей с координатами",
                "stat",
            )
        )
        self.list = QListWidget()
        self.plot = Plot(self)
        self.root.addWidget(self.plot)
        self.root.addWidget(
            label(
                "Обзор ↕   •   Шкала по записям, мм    •    РК: оранжевый >, голубой — остальные    •    Бирюзовый — карточки и проекции рамок"
            )
        )
        body = QHBoxLayout()
        self.root.addLayout(body, 1)
        body.addWidget(self.list, 2)
        right = QVBoxLayout()
        body.addLayout(right, 3)
        self.info = label("")
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        self.image = label("")
        self.image.setFixedSize(600, 244)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet("background:#060a10")
        right.addWidget(self.image)
        self.frame = QComboBox()
        self.open = button("Открыть кадр", self.open_frame, True)
        line(right, self.frame, None, self.open)
        self.caption = label(
            "U   " + (r.get("journal") or r["warning"] or "Нет записи в журнале")
        )
        self.caption.setWordWrap(True)
        self.root.addWidget(self.caption)
        self.root.addWidget(
            label(
                "Проекция рамки — ориентир по двум отметкам мерника. Шкала не задаёт полную длину шва. Записи без пары возрастающих координат вне шкалы."
            )
        )
        for j, (a, b, src, text, rr) in enumerate(self.events, 1):
            self.list.addItem(f"{j:02}    {a:g}–{b:g} мм    ·    {text}    /    {src}")
        for v in self.rows:
            self.frame.addItem("Экспозиция " + str(v["exposure"]))
        self.gen = 0
        self.frame.currentIndexChanged.connect(self.load)
        self.frame.activated.connect(
            lambda *_: self.info.setText(
                "Обзор выбранного кадра • сверьте отметки мерника с интервалом"
            )
        )
        self.frame.setCurrentIndex(r["exposure"] - 1)
        self.list.currentRowChanged.connect(self.choose)
        if self.events:
            self.list.setCurrentRow(0)
        else:
            self.info.setText(
                "Нет интервалов. Задайте две отметки мерника в разделе «Дефекты» и разметьте участок."
            )
            self.frame.setCurrentIndex(r["exposure"] - 1)
            self.load()

    def choose(self, i):
        if i < 0:
            return
        self.plot.update()
        a, b, src, txt, r = self.events[i]
        hits = [k for k, (lo, hi, _) in self.rulers.items() if lo <= a and hi >= b]
        number = r["exposure"] if r else hits[0] if len(hits) == 1 else None
        self.info.setText(
            f"{a:g}–{b:g} мм   ·   {txt}   /   "
            + (
                f"Экспозиция {number}"
                if number
                else "Нет однозначной привязки. Кадр только для обзора."
            )
        )
        if number:
            self.frame.setCurrentIndex(number - 1)
        self.load()

    def load(self, *args):
        self.gen += 1
        g = self.gen
        self.image.setText("Загрузка…")

        def done(a):
            if not self.stop.is_set() and self.gen == g:
                self.image.setPixmap(QPixmap.fromImage(dv.qimage_gray(a)))

        def fail(m):
            if not self.stop.is_set() and self.gen == g:
                self.image.setText(m)

        self.w.submit(
            render,
            (self.rows[self.frame.currentIndex()], False, True, 600, 244),
            done,
            fail,
            background=True,
        )

    def open_frame(self):
        r = self.rows[self.frame.currentIndex()]
        if self.list.currentRow() >= 0:
            source = self.events[self.list.currentRow()][4]
            if (
                source
                and source["exposure"] == r["exposure"]
                and source["status"] == "positive"
                and self.events[self.list.currentRow()][2] == "Проекция"
            ):
                r = source
        self.jump(r)


class Gallery(Page):
    def __init__(self, c):
        super().__init__(c, "Галерея")
        self.resize(1140, 710)
        self.scope = QComboBox()
        self.scope.addItems(
            ["Подтверждённые рамки", "Отклонённые подсказки", "Экспозиции выборки"]
        )
        if not any(r["status"] == "positive" for r in c.model.rows):
            self.scope.setCurrentIndex(2)
        self.vision = QCheckBox("VISION 65 %")
        self.flip = QCheckBox("Отразить по вертикали")
        self.flip.setChecked(True)
        self.counter = label("")
        self.back = button("‹", lambda: self.show_page(self.page - 1))
        self.next = button("›", lambda: self.show_page(self.page + 1))
        line(
            self.root,
            self.scope,
            self.vision,
            self.flip,
            None,
            self.counter,
            self.back,
            self.next,
        )
        self.tiles = []
        grid = QGridLayout()
        self.root.addLayout(grid, 1)
        for i in range(6):
            tile = QWidget()
            lay = QVBoxLayout(tile)
            img = button("", lambda i=i: self.jump(self.data[self.page * 6 + i]))
            img.setFixedSize(336, 207)
            img.setStyleSheet(
                "QPushButton{background:#050a10;border:1px solid #27394b;padding:0} QPushButton:hover{border:2px solid #4ed9bc}"
            )
            title = label("", "title")
            title.setStyleSheet("font-size:14px;color:#67e4c9")
            desc = label("")
            lay.addWidget(img)
            lay.addWidget(title)
            lay.addWidget(desc)
            grid.addWidget(tile, i // 3, i % 3)
            self.tiles.append((tile, img, title, desc))
        self.page = 0
        self.gen = 0
        self.scope.currentIndexChanged.connect(lambda *_: self.show_page(0))
        for cb in (self.vision, self.flip):
            cb.clicked.connect(lambda *_: self.show_page(self.page))
        self.root.addWidget(
            label(
                "Нажмите миниатюру для открытия. Для фрагмента окно и усиление рассчитываются локально. Миниатюры предназначены для навигации."
            )
        )
        self.show_page(0)

    def show_page(self, n):
        from PySide6.QtGui import QIcon
        from PySide6.QtCore import QSize

        self.gen += 1
        g = self.gen
        idx = self.scope.currentIndex()
        self.data = (
            unique(self.c.model.rows)
            if idx == 2
            else [
                r
                for r in self.c.model.rows
                if r["status"] == ("positive", "negative")[idx]
            ]
        )
        pages = max(1, math.ceil(len(self.data) / 6))
        self.page = max(0, min(n, pages - 1))
        self.back.setEnabled(self.page > 0)
        self.next.setEnabled(self.page + 1 < pages)
        self.counter.setText(
            f"{len(self.data)} записей    /    {self.page+1} из {pages}"
        )
        part = self.data[self.page * 6 : self.page * 6 + 6]
        for j, (tile, img, title, desc) in enumerate(self.tiles):
            tile.setVisible(j < len(part))
            if j >= len(part):
                continue
            r = part[j]
            title.setText(f"{r['name']}    /    № {r['exposure']}")
            desc.setText(
                f"{r['code'] or r['result'] or 'Без класса'}    ·    {r['line']}   {r['joint']}"
            )
            img.setIcon(QIcon())
            img.setText("Загрузка…")

        def load(i):
            if self.stop.is_set() or g != self.gen or i >= len(part):
                return
            btn = self.tiles[i][1]

            def done(a):
                if self.stop.is_set() or g != self.gen:
                    return
                if isinstance(a, str):
                    btn.setText("Нет предпросмотра")
                    btn.setToolTip(a)
                else:
                    btn.setText("")
                    btn.setIconSize(QSize(a.shape[1], a.shape[0]))
                    btn.setIcon(QIcon(QPixmap.fromImage(dv.qimage_gray(a))))
                load(i + 1)

            self.w.submit(
                render,
                (part[i], self.vision.isChecked(), self.flip.isChecked(), 330, 201),
                done,
                done,
                background=True,
            )

        load(0)


def atom(path, data):
    temp = path.with_name(uuid4().hex + ".tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def pack(folder, rows, deep, save_raw, stop, progress):
    """Disk checkpoint per exposure. A new manifest is committed only at completion."""
    from AICenter import checkpoint, eligible, verify_card, crop_bounds

    root = Path(folder) / "RedUsersLab_Collector_1545"
    root.mkdir(parents=True,exist_ok=True)
    for name in ("thumbs", "samples"):
        (root / name).mkdir(exist_ok=True)
    started = time.monotonic()
    by = {}
    for r in rows:
        if r["exposure"]:
            by.setdefault((r["path"], r["exposure"]), []).append(r)
    frames = unique(rows)
    totals = Counter()
    totals["issues"] = len({r["path"] for r in rows if not r["exposure"]})
    log = root / ("index_" + uuid4().hex[:10] + ".jsonl")
    tmp = log.with_suffix(".partial")
    status_file = log.with_suffix(".progress.json")
    preview_hashes = set()
    def publish(done):
        state = dict(version=VERSION, processed=done, selected=len(frames),
                     totals=dict(totals), partial=tmp.name, sha256_enabled=deep)
        atom(status_file, json.dumps(state, ensure_ascii=False, indent=2).encode())
    classes = Counter()
    examples = Counter()
    files = {r["path"]: r for r in frames}
    file_codes = Counter()
    for r in files.values():
        for code in set(
            re.findall(r"(?:[A-F][a-d]|H(?=\s*=)|ДНО)", r.get("journal", ""))
        ):
            file_codes[code] += 1
    last = None
    seen = set()
    with (
        closing(sqlite3.connect(root / "state.sqlite3")) as db,
        tmp.open("w", encoding="utf-8") as out,
    ):
        db.execute("create table if not exists files(id text primary key, digest text)")
        publish(0)
        for i, r in enumerate(frames):
            if i and (i % 100 == 0 or stop.is_set()):
                out.flush()
                publish(i)
            checkpoint(stop)
            progress[:] = [i, len(frames), totals["resumed"], totals["samples"]]
            path = r["path"]
            exp = r["exposure"]
            try:
                dv.verify_source(path, r["stamp"])
                if last != path:
                    last = None
                    sid = hashlib.sha256(
                        json.dumps([path, *r["stamp"]]).encode()
                    ).hexdigest()
                    identity = sid
                    if deep:
                        found = db.execute(
                            "select digest from files where id=?", (sid,)
                        ).fetchone()
                        if found:
                            identity = found[0]
                        else:
                            sha = hashlib.sha256()
                            with open(path, "rb") as stream:
                                for chunk in iter(lambda: stream.read(2**20), b""):
                                    checkpoint(stop)
                                    sha.update(chunk)
                            dv.verify_source(path, r["stamp"])
                            identity = sha.hexdigest()
                            db.execute(
                                "insert or replace into files values(?,?)",
                                (sid, identity),
                            )
                            db.commit()
                    index = dv.build_index(path, [])
                    if identity in seen:
                        totals["duplicate_files"] += 1
                    seen.add(identity)
                    last = path
                f = index[exp - 1]
                raw = None
                stem = f"{identity}_{exp:04}"
                thumb = "thumbs/" + stem + ".jpg"
                dest = root / thumb
                jpeg = dest.read_bytes() if dest.is_file() else b""
                if (jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
                    and cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0) is not None):
                    totals["resumed"] += 1
                else:
                    raw = dv.read_checked_frame(path, r["stamp"], f)
                    mini = cv2.resize(
                        raw.astype(np.float32),
                        (
                            max(1, round(raw.shape[1] * min(1, 640 / max(raw.shape)))),
                            max(1, round(raw.shape[0] * min(1, 640 / max(raw.shape)))),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                    img = dv.display8(
                        dv.normalize_raw(mini, f["photo"], dv.robust_limits(raw))
                    )
                    ok, encoded = cv2.imencode(
                        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 84]
                    )
                    if not ok:
                        raise ValueError("Ошибка JPEG")
                    jpeg = encoded.tobytes()
                    atom(dest, jpeg)
                preview_hash = hashlib.sha256(jpeg).hexdigest()
                entries = []
                for item in by[path, exp]:
                    checkpoint(stop)
                    if not eligible(item):
                        continue
                    verify_card(item)
                    x, y, a, b = crop_bounds(item["box"], (f["height"], f["width"]))
                    u, v, m, n = item["box"]
                    row = dict(
                        status=item["status"],
                        code=item["code"] or None,
                        mode=item["mode"],
                        source_box=item["box"],
                        crop_xyxy=[x, y, a, b],
                        bbox=[u - x, v - y, m - x, n - y],
                    )
                    if save_raw:
                        file = (
                            "samples/"
                            + stem
                            + "_"
                            + "_".join(map(str, item["box"]))
                            + ".npy"
                        )
                        sample = root / file
                        if not sample.exists():
                            if raw is None:
                                raw = dv.read_checked_frame(path, r["stamp"], f)
                            import io

                            buf = io.BytesIO()
                            np.save(buf, raw[y:b, x:a], allow_pickle=False)
                            atom(sample, buf.getvalue())
                        row["file"] = file
                    entries.append(row)
                dv.verify_source(path, r["stamp"])
                if entries:
                    verify_card(r)
                raw = None
                payload = dict(
                    source_id=identity,
                    sha256=identity if deep else None,
                    name=r["name"],
                    exposure=exp,
                    shape=[f["height"], f["width"]],
                    photo=f["photo"],
                    preview=thumb,
                    preview_sha256=preview_hash,
                    journal_result=r["result"],
                    journal_U_file_level=r.get("journal", ""),
                    labels=entries,
                    coordinates="original pixels, xyxy exclusive. Negative rejects only the proposal.",
                )
                for e in entries:
                    examples[e["status"]] += 1
                    if e["status"] == "positive":
                        code = e["code"]
                        classes[
                            (
                                code
                                if re.fullmatch(r"[A-F][a-d]|H|OTHER|O", code or "")
                                else "other"
                            )
                        ] += 1
                if preview_hash in preview_hashes:
                    totals["repeated_previews"] += 1
                preview_hashes.add(preview_hash)
                totals["frames"] += 1
                totals["samples"] += len(entries)
            except InterruptedError:
                raise
            except (
                ValueError,
                OSError,
                RuntimeError,
                IndexError,
                KeyError,
                TypeError,
            ) as exc:
                if isinstance(exc, OSError) and exc.errno == 28:
                    raise
                payload = dict(error=str(exc), name=r["name"], exposure=exp)
                totals["errors"] += 1
            out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        out.flush()
        publish(len(frames))
        checkpoint(stop)
    tmp.replace(log)
    report = dict(
        version=VERSION,
        elapsed_seconds=round(time.monotonic() - started, 2),
        selected_files=len(files),
        selected_exposures=len(frames),
        selected_bytes=sum(f["stamp"][0] for f in files.values()),
        linked_files=sum(bool(f["linked"]) for f in files.values()),
        repairs=sum(f["result"].casefold() == "ремонт" for f in files.values()),
        file_level_code_counts=file_codes,
        reviewed_proposals=examples,
        positive_classes=classes,
        sha256_enabled=deep,
        save_raw=save_raw,
        totals=dict(totals),
    )
    atom(
        log.with_suffix(".summary.json"),
        json.dumps(report, indent=2, ensure_ascii=False).encode(),
    )
    status_file.unlink(missing_ok=True)
    return log, totals


def make_bundle(log, limit=20 * 1024 * 1024):
    """Optional small preview archive only. No raw pixels or filenames in index."""
    dst = log.with_suffix(".zip")
    temp = dst.with_suffix(".zip.tmp")
    seen = set()
    try:
        with zipfile.ZipFile(temp, "w") as z, log.open(encoding="utf-8") as stream:
            for line_ in stream:
                row = json.loads(line_)
                item = row.get("preview")
                if not item or item in seen:
                    continue
                src = log.parent / item
                if z.fp.tell() + src.stat().st_size + 256 * (len(seen) + 1) > limit:
                    break
                seen.add(item)
                z.write(src, f"view_{len(seen):04}.jpg")
                if len(seen) >= 100:
                    break
        if not seen:
            raise ValueError("Нет миниатюр")
        temp.replace(dst)
        return dst, len(seen)
    finally:
        temp.unlink(missing_ok=True)


class Collector(Page):
    def __init__(self, c):
        super().__init__(c, "AI Data Collector")
        self.resize(820, 525)
        self.rows = list(c.model.rows)
        self.progress = [0, 0, 0, 0]
        self.running = False
        self.log = None
        frames = unique(self.rows)
        files = {r["path"]: r["stamp"][0] for r in frames}
        self.root.addWidget(
            label(
                f"Выборка   /   {len(files)} DCM    •    {len(frames)} экспозиций    •    {sum(files.values())/2**20:,.1f} МиБ",
                "stat",
            )
        )
        self.root.addWidget(
            label(
                "Локальная обработка    /    Один кадр за раз    ·    CPU    ·    Без отправки файлов"
            )
        )
        self.deep = QCheckBox(
            "SHA-256 для поиска точных копий  ·  дополнительное чтение файлов"
        )
        self.raw = QCheckBox("Сохранять исходные фрагменты проверенных рамок (.npy)")
        self.raw.setChecked(True)
        self.root.addWidget(self.deep)
        self.root.addWidget(self.raw)
        self.root.addWidget(
            label(
                "Без SHA-256 кэш сверяется по пути, размеру и времени изменения. Для продолжения выберите ту же папку."
            )
        )
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.root.addWidget(self.bar)
        self.summary = label(
            "Будут созданы обзорные JPEG, индекс JSONL и локальный кэш.", "stat"
        )
        self.summary.setWordWrap(True)
        self.root.addWidget(self.summary)
        self.note = label(
            "Журнал хранится отдельно от меток. Копии могут ссылаться на общий файл. Перед обучением проверьте дубли и разметку."
        )
        self.note.setWordWrap(True)
        self.root.addWidget(self.note)
        self.root.addStretch()
        self.run = button("Папка и запуск", self.start, True)
        self.run.setEnabled(bool(frames))
        self.cancel = button("Остановить", self.stop.set)
        self.cancel.setEnabled(False)
        self.zip = button("Обзорный ZIP до 20 МиБ", self.bundle)
        self.zip.setEnabled(False)
        line(
            self.root,
            self.run,
            self.cancel,
            None,
            self.zip,
            button("Закрыть", self.reject),
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.finished.connect(lambda *_: self.timer.stop())
        self.closed = False
        self.finished.connect(self.end)

    def end(self, *args):
        self.closed = True

    def tick(self):
        i, n, reused, labels = self.progress
        self.bar.setValue(int(i * 100 / max(1, n)))
        self.summary.setText(
            f"Экспозиции {i} / {n}     •     Из кэша {reused}     •     Метки {labels}"
        )

    def start(self, path=None):
        folder = path or QFileDialog.getExistingDirectory(
            self, "Локальная папка для коллекции"
        )
        if not folder or self.running:
            return
        self.stop.clear()
        self.log = None
        self.running = True
        self.progress[:] = [0, 0, 0, 0]
        for b in (self.run, self.deep, self.raw, self.zip):
            b.setEnabled(False)
        self.cancel.setEnabled(True)
        self.timer.start(250)
        self.w.submit(
            pack,
            (
                folder,
                self.rows,
                self.deep.isChecked(),
                self.raw.isChecked(),
                self.stop,
                self.progress,
            ),
            self.complete,
            self.fail,
            background=True,
        )

    def reset(self):
        self.timer.stop()
        self.running = False
        self.cancel.setEnabled(False)
        for b in (self.run, self.deep, self.raw):
            b.setEnabled(True)

    def fail(self, m):
        if self.closed:
            return
        self.reset()
        self.summary.setText(m)
        self.note.setText(
            "Готовые файлы кэша сохранены. Повторите запуск в той же папке."
        )

    def complete(self, pair):
        if self.closed:
            return
        self.reset()
        self.log, t = pair
        self.bar.setValue(100)
        self.summary.setText(
            f"Кадры {t['frames']}   •   Из кэша {t['resumed']}   •   Метки {t['samples']}   •   Ошибки {t['errors']+t['issues']}"
            + f"   •   Повторы JPEG {t['repeated_previews']}"
            + (
                f"   •   Копии DCM {t['duplicate_files']}"
                if self.deep.isChecked()
                else ""
            )
        )
        self.note.setText(
            "Локальный индекс и сводка без снимков сохранены в "
            + str(self.log.parent)
            + "\nДля передачи статистики: "
            + self.log.with_suffix(".summary.json").name
        )
        self.zip.setEnabled(bool(t["frames"]))

    def bundle(self):
        if (
            QMessageBox.question(
                self,
                "Обзорные JPEG",
                "Сохранить до 100 первых уникальных миниатюр? На изображениях могут остаться маркировки. Проверьте их перед передачей.",
            )
            != QMessageBox.Yes
        ):
            return
        try:
            path, n = make_bundle(self.log)
            self.note.setText(
                f"Обзорных изображений {n}   /   {path}\nСводка без снимков: {self.log.with_suffix('.summary.json').name}"
            )
        except Exception as e:
            self.note.setText(str(e))


def show(c, kind):
    if c.task:
        return
    if c.delay.isActive():
        c.delay.stop()
        c.filter()
    if not c.model.rows:
        c.w.info_message("Выборка пуста. Проверьте архив и фильтры.")
        return
    if kind == "map":
        r = c.current()
        if not r or not r["exposure"]:
            c.w.info_message("Выберите доступную экспозицию.")
            return
        d = Map(c, r)
    elif kind == "gallery":
        d = Gallery(c)
    else:
        d = Collector(c)
    d.exec()
    if d.target:
        c.target = d.target
        c.accept()
    d.deleteLater()
