"""RedUsersLab AI 1.5.5.5 • © Алексей Ефесов. Local review catalogue."""

import hashlib
import json
import os
import shutil
import threading
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QAbstractTableModel, QModelIndex
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QComboBox,
    QTableView,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QHeaderView,
    QAbstractItemView,
    QFileDialog,
    QMessageBox,
    QWidget,
    QProgressBar,
    QCheckBox,
)
import Atlas
import DefectVision as dv
import RedUsersLab as archive

KEY = "indication_reviews_v1"
VERSION = Atlas.VERSION = "1.5.5.5"
STATUS = {
    "positive": "Подтверждено",
    "negative": "Отклонено",
    "empty": "Нет решений",
    "issue": "Проверить",
    "conflict": "Конфликт",
}
MODES = {
    "manual": "Вручную",
    "round": "Округлые",
    "edge": "Края",
    "centre": "Центр",
    "group": "Группы пор",
}
COLORS = {
    "positive": "#61dfbf",
    "negative": "#ff949b",
    "empty": "#99abc1",
    "issue": "#ffd08d",
    "conflict": "#ffb469",
}


def checkpoint(stop):
    if stop.is_set():
        raise InterruptedError("Операция отменена")


def record_path(folder, path, stamp):
    key = "|".join((os.path.normcase(str(Path(path).resolve())), *map(str, stamp)))
    return Path(folder) / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def read_file(f, folder, stop):
    path = f["path"]
    stamp = (f["size"], f["mtime"])
    dv.verify_source(path, stamp)
    card = record_path(folder, path, stamp)
    revision = dv.file_stamp(card) if card.is_file() else None
    record = json.loads(card.read_text(encoding="utf-8-sig")) if revision else None
    frames = dv.build_index(path, []) if revision or not f["frames"] else None
    count = len(frames) if frames else f["frames"]
    if revision and len(record["frames"]) != count:
        raise ValueError("Число кадров карточки изменилось")
    if not 1 <= count <= dv.MAX_EXPOSURES:
        raise ValueError("Неверное число экспозиций")
    base = dict(
        path=path,
        name=f["name"],
        stamp=stamp,
        card=card,
        revision=revision,
        report=f["report"] or "",
        line=f["line"] or "",
        joint=f["joint"] or "",
        result=f["result"] or "",
        linked=bool(f["linked"]),
        warning=f["warning"] or "",
        journal=f.get("defects") or "",
    )
    rows = []
    for i in range(count):
        checkpoint(stop)
        labels = record["frames"][i].get(KEY, {}) if revision else {}
        fr = record["frames"][i] if revision else {}
        ruler = fr.get("ruler")
        frame = dict(
            base,
            exposure=i + 1,
            cards=fr.get("defect_cards", []),
            ruler=ruler,
            ruler_present=bool(ruler and ruler.get("line") in fr.get("lines", [])),
        )
        if not labels:
            rows.append(dict(frame, status="empty", mode="", code="", key="", box=None))
            continue
        seen = {}
        for key, entry in labels.items():
            status, mode = entry["status"], entry["mode"]
            code = entry.get("class_code") or ""
            box = entry["bbox"]
            x, y, a, b = box
            if (
                not all(type(v) is int for v in box)
                or not 0 <= x < a <= frames[i]["width"]
                or not 0 <= y < b <= frames[i]["height"]
                or mode not in MODES
                or status not in ("positive", "negative")
                or not isinstance(code, str)
            ):
                raise ValueError(f"Недопустимая метка в кадре {i+1}")
            row = dict(
                frame,
                status=status,
                mode="group" if key.startswith("group:") else mode,
                code=code if status == "positive" else "",
                key=key,
                box=box,
                updated=entry.get("updated"),
            )
            previous = seen.get(tuple(box))
            if previous:
                if (previous["status"], previous["code"]) != (status, row["code"]):
                    previous.update(
                        status="conflict", warning="Разные решения по одной рамке"
                    )
                continue
            seen[tuple(box)] = row
            rows.append(row)
    dv.verify_source(path, stamp)
    if revision:
        dv.verify_source(card, revision)
    return rows


def collect(db_path, folder, extra, stop, progress):
    with closing(archive.database_connect(db_path)) as db:
        files = {
            r["path"]: dict(r)
            for r in db.execute(
                """
        SELECT f.*, m.frames, j.report,j.line,j.joint,j.result,j.defects,l.journal_id linked,
        CASE WHEN l.path IS NOT NULL THEN '' ELSE COALESCE(n.reason,'Без связи с журналом') END warning
        FROM files f LEFT JOIN archive_meta m ON m.path=f.path AND m.mtime=f.mtime AND m.size=f.size
        LEFT JOIN links l ON l.path=f.path AND l.size=f.size AND l.mtime=f.mtime
        LEFT JOIN journal j ON j.id=l.journal_id
        LEFT JOIN (SELECT jj.report_key, max(nn.reason) reason FROM match_notes nn
                   JOIN journal jj ON jj.id=nn.journal_id GROUP BY jj.report_key) n
                   ON n.report_key=f.report_key WHERE lower(substr(f.name,-4))='.dcm' ORDER BY f.name"""
            )
        }
    for path in extra:
        if Path(path).suffix.lower() != ".dcm":
            continue
        key = archive.normalized_path(path)
        if key not in files:
            try:
                size, mtime = dv.file_stamp(path)
            except OSError:
                size, mtime = -1, -1
            files[key] = dict(
                path=str(path),
                name=Path(path).name,
                size=size,
                mtime=mtime,
                report="",
                line="",
                joint="",
                result="",
                linked=False,
                warning="Вне архива",
                frames=None,
            )
    rows = []
    for i, f in enumerate(files.values()):
        checkpoint(stop)
        progress[:] = [i + 1, len(files)]
        try:
            rows.extend(read_file(f, folder, stop))
        except InterruptedError:
            raise
        except Exception as exc:
            rows.append(
                dict(
                    path=f["path"],
                    name=f["name"],
                    report=f["report"] or "",
                    line=f["line"] or "",
                    joint=f["joint"] or "",
                    result=f["result"] or "",
                    linked=bool(f["linked"]),
                    status="issue",
                    exposure=0,
                    mode="",
                    box=None,
                    key="",
                    code="",
                    warning=str(exc),
                )
            )
    for r in rows:
        r["text"] = (
            r.get("journal", "").casefold()
            + " "
            + " ".join(
                str(r[k])
                for k in (
                    "name",
                    "report",
                    "line",
                    "joint",
                    "result",
                    "code",
                    "warning",
                )
            ).casefold()
        )
    return rows


def stats(rows):
    known = {(r["path"], r["exposure"]) for r in rows if r["exposure"]}
    done = {
        (r["path"], r["exposure"])
        for r in rows
        if r["status"] in ("positive", "negative")
    }
    return dict(
        files=len({r["path"] for r in rows}),
        frames=len(known),
        reviewed=len(done),
        states=Counter(r["status"] for r in rows),
        manual=sum(r["mode"] == "manual" and r["status"] == "positive" for r in rows),
        classes=Counter(
            r["code"] or "Без класса" for r in rows if r["status"] == "positive"
        ),
    )


def get_frame(r):
    dv.verify_source(r["path"], r["stamp"])
    frame = dv.build_index(r["path"], [])[r["exposure"] - 1]
    return dv.read_checked_frame(r["path"], r["stamp"], frame), frame


def crop_bounds(box, shape):
    x, y, a, b = box
    pad = max(32, max(a - x, b - y) // 2)
    return (
        max(0, x - pad),
        max(0, y - pad),
        min(shape[1], a + pad),
        min(shape[0], b + pad),
    )


def preview(r):
    raw, frame = get_frame(r)
    box = r["box"]
    if box:
        x, y, a, b = crop_bounds(box, raw.shape)
        raw = raw[y:b, x:a]
    factor = min(300 / raw.shape[1], 240 / raw.shape[0])
    data = dv.display8(dv.normalize_raw(raw, frame["photo"], dv.robust_limits(raw)))
    img = cv2.resize(
        data,
        (max(1, round(raw.shape[1] * factor)), max(1, round(raw.shape[0] * factor))),
        interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST,
    )
    if box:
        u, v, m, n = box
        cv2.rectangle(
            img,
            (int((u - x) * factor), int((v - y) * factor)),
            (int((m - x) * factor) - 1, int((n - y) * factor) - 1),
            0,
            3,
        )
        cv2.rectangle(
            img,
            (int((u - x) * factor), int((v - y) * factor)),
            (int((m - x) * factor) - 1, int((n - y) * factor) - 1),
            255,
            1,
        )
    return img


def eligible(r):
    return r["status"] == "negative" or (r["status"] == "positive" and bool(r["code"]))


def verify_card(row):
    try:
        dv.verify_source(row["card"], row["revision"])
    except (ValueError, OSError) as exc:
        raise ValueError(
            "Карточка изменилась. Нажмите «Обновить» и проверьте выборку."
        ) from exc


def export_samples(parent, rows, stop, progress):
    """Export local native pixels. Negative = rejected proposal only."""
    chosen = sorted(
        (r for r in rows if eligible(r)), key=lambda r: (r["path"], r["exposure"])
    )
    if not chosen:
        raise ValueError("Нет проверенных рамок с классом или отклонённых подсказок")
    name = (
        "RedUsersLab_AI_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    )
    root = Path(parent) / name
    temp = root.with_name("." + name + ".tmp")
    temp.mkdir()
    try:
        last = last_frame = None
        seen, sources = {}, {}
        data = []
        for i, r in enumerate(chosen):
            checkpoint(stop)
            progress[:] = [i + 1, len(chosen)]
            path = r["path"]
            if path != last:
                dv.verify_source(path, r["stamp"])
                verify_card(r)
                digest = hashlib.sha256()
                with open(path, "rb") as src:
                    for part in iter(lambda: src.read(1048576), b""):
                        checkpoint(stop)
                        digest.update(part)
                sha = digest.hexdigest()
                sources[path] = r
                last, last_frame = path, None
            if r["exposure"] != last_frame:
                raw, frame = get_frame(r)
                last_frame = r["exposure"]
            signature = (sha, last_frame, tuple(r["box"]))
            decision = (r["status"], r["code"])
            if signature in seen:
                if seen[signature] != decision:
                    raise ValueError(
                        "Конфликт решений в копиях DCM. Проверьте выборку."
                    )
                continue
            seen[signature] = decision
            x, y, a, b = crop_bounds(r["box"], raw.shape)
            u, v, m, n = r["box"]
            file = f"{len(data)+1:06}.npy"
            np.save(temp / file, raw[y:b, x:a], allow_pickle=False)
            data.append(
                dict(
                    file=file,
                    sha256=sha,
                    exposure=last_frame,
                    photo=frame["photo"],
                    shape_hw=raw.shape,
                    dtype=str(raw.dtype),
                    source_box=r["box"],
                    crop_xyxy=[x, y, a, b],
                    bbox=[u - x, v - y, m - x, n - y],
                    mode=r["mode"],
                    scope=(
                        "group only" if r["mode"] == "group" else "individual proposal"
                    ),
                    status=r["status"],
                    class_code=r["code"] or None,
                )
            )
        for path, r in sources.items():
            dv.verify_source(path, r["stamp"])
            verify_card(r)
        checkpoint(stop)
        meta = dict(
            version=VERSION,
            coordinates="xyxy exclusive, bbox in crop. Exposure starts at 1.",
            scope="Partial annotations. Negative rejects a proposal only. Other pixels are unlabeled. Group splits by source and weld.",
            samples=data,
        )
        (temp / "manifest.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temp.rename(root)
        return root, len(data)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


class Model(QAbstractTableModel):
    headers = ("Файл", "Кадр", "Линия", "Стык", "Класс", "Источник", "Статус")

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []

    def rowCount(self, parent=QModelIndex()):
        return len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, i, orientation, role):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[i]

    def data(self, index, role):
        if not index.isValid():
            return
        r = self.rows[index.row()]
        if role == Qt.DisplayRole:
            return (
                r["name"],
                str(r["exposure"] or "—"),
                r["line"],
                r["joint"],
                r["code"],
                MODES.get(r["mode"], ""),
                STATUS[r["status"]],
            )[index.column()]
        if role == Qt.ForegroundRole and index.column() == 6:
            return QColor(COLORS[r["status"]])
        if role == Qt.ToolTipRole:
            return r["path"] + "\n" + r["warning"]


class Center(QDialog):
    def __init__(self, w):
        super().__init__(w)
        self.w = w
        self.setWindowTitle("RedUsersLab AI   /   Центр обучения")
        self.resize(1240, 765)
        self.rows = []
        self.target = None
        self.alive = True
        self.task = None
        self.generation = 0
        self.stop = threading.Event()
        self.progress = [0, 0]
        self.setStyleSheet("""
        QDialog {background:#0d141e}
        QTableView {background:#101925;alternate-background-color:#141f2d;border:1px solid #263549;
        selection-background-color:#214d51;selection-color:white;outline:none}
        QHeaderView::section {background:#1b2939;color:#b1c6da;padding:9px;border:0;text-align:left}
        QLabel#metric {background:#172333;border:1px solid #28394c;border-radius:8px;padding:12px}
        QPushButton#main {background:#166358;border-color:#228477;color:white;font-weight:bold}
        QProgressBar {background:#25354a;border:0;border-radius:3px}
        QProgressBar::chunk {background:#49d6ba;border-radius:3px}
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        def line():
            row = QHBoxLayout()
            row.setSpacing(9)
            root.addLayout(row)
            return row

        head = line()
        head.addWidget(
            QLabel(
                '<b style="font-size:21px">RedUsersLab <span style="color:#5ae5c5">AI</span></b>　 Центр обучения'
            )
        )
        head.addStretch()
        self.atlas_buttons = []
        for title, kind in [
            ("Карта шва", "map"),
            ("Галерея", "gallery"),
            ("AI Data Collector", "collector"),
        ]:
            btn = w.button(title, lambda k=kind: Atlas.show(self, k))
            self.atlas_buttons.append(btn)
            head.addWidget(btn)
            if kind == "collector":
                btn.setObjectName("main")
        self.extra = QCheckBox("Добавить открытые DCM вне архива")
        head.addWidget(self.extra)
        self.reload = w.button("Обновить", self.refresh)
        head.addWidget(self.reload)
        self.extra.clicked.connect(self.refresh)
        row = line()
        self.cards = []
        for _ in range(5):
            item = QLabel("…")
            item.setObjectName("metric")
            row.addWidget(item, 1)
            self.cards.append(item)
        self.cover = QProgressBar()
        self.cover.setFixedHeight(6)
        self.cover.setTextVisible(False)
        root.addWidget(self.cover)
        self.distribution = QLabel()
        self.distribution.setWordWrap(True)
        self.distribution.setTextFormat(Qt.PlainText)
        root.addWidget(self.distribution)
        row = line()
        self.query = QLineEdit()
        self.query.setPlaceholderText("Файл, линия, стык, запись U…")
        row.addWidget(self.query, 1)
        self.state, self.code, self.origin, self.link = [QComboBox() for _ in range(4)]
        self.state.addItem("Все решения", "")
        for key, label in STATUS.items():
            self.state.addItem(label, key)
        self.origin.addItem("Все источники", "")
        for key, label in MODES.items():
            self.origin.addItem(label, key)
        self.link.addItems(
            [
                "Весь список",
                "Связаны с РК",
                "Без связи с РК",
                "Ремонт по РК",
                "Годен по РК",
            ]
        )
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.filter)
        self.query.textChanged.connect(lambda: self.delay.start(160))
        for field in (self.state, self.code, self.origin, self.link):
            row.addWidget(field)
            field.currentIndexChanged.connect(self.filter)
        middle = line()
        self.grid = QTableView()
        self.model = Model(self)
        self.grid.setModel(self.model)
        self.grid.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.grid.setSelectionMode(QAbstractItemView.SingleSelection)
        self.grid.verticalHeader().hide()
        self.grid.verticalHeader().setDefaultSectionSize(34)
        self.grid.setShowGrid(False)
        self.grid.setAlternatingRowColors(True)
        for i, width in enumerate((177, 56, 145, 66, 74, 98, 130)):
            self.grid.setColumnWidth(i, width)
        self.grid.horizontalHeader().setStretchLastSection(True)
        self.grid.selectionModel().currentRowChanged.connect(self.show_row)
        self.grid.doubleClicked.connect(self.jump)
        middle.addWidget(self.grid, 1)
        side = QWidget()
        side.setFixedWidth(316)
        panel = QVBoxLayout(side)
        panel.setContentsMargins(6, 0, 0, 0)
        middle.addWidget(side)
        panel.addWidget(QLabel("Исходные GV   /   Автоокно"))
        self.image = QLabel()
        self.image.setFixedSize(306, 244)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet("background:#060a10;border-radius:6px;color:#99b2ca")
        panel.addWidget(self.image)
        self.info = w.label()
        self.info.setTextFormat(Qt.PlainText)
        panel.addWidget(self.info)
        panel.addStretch()
        self.open_btn = w.button("Открыть экспозицию", self.jump)
        self.open_btn.setObjectName("main")
        panel.addWidget(self.open_btn)
        root.setStretchFactor(middle, 1)
        foot = line()
        self.message = w.label()
        foot.addWidget(self.message, 1)
        self.cancel = w.button("Отмена", self.stop.set)
        foot.addWidget(self.cancel)
        self.export = w.button("Экспорт выборки", self.save)
        foot.addWidget(self.export)
        foot.addWidget(w.button("Закрыть", self.reject))
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        self.finished.connect(self.finish)
        self.refresh()

    def finish(self, *args):
        self.alive = False
        self.stop.set()
        self.clock.stop()
        self.delay.stop()
        self.generation += 1

    def tick(self):
        i, n = self.progress
        self.message.setText(f"{self.task}   {i} / {n}" if n else self.task or "")

    def busy(self, task):
        self.task = task
        self.stop.clear()
        self.progress[:] = [0, 0]
        self.cancel.setVisible(bool(task))
        for widget in (
            *self.atlas_buttons,
            self.extra,
            self.reload,
            self.grid,
            self.query,
            self.state,
            self.code,
            self.origin,
            self.link,
        ):
            widget.setEnabled(not task)
        if task:
            self.open_btn.setEnabled(False)
            self.export.setEnabled(False)
            self.tick()
            self.clock.start(150)
        else:
            self.clock.stop()
            self.filter()

    def failed(self, msg):
        if self.alive:
            self.busy(None)
            self.message.setText(msg)

    def refresh(self, *args):
        if self.task:
            return
        self.rows = []
        self.filter()
        self.busy("Сверка карточек")

        def loaded(rows):
            if not self.alive:
                return
            self.rows = rows
            s = stats(rows)
            st = s["states"]
            metrics = [
                ("DCM", s["files"]),
                ("Кадры с решениями", f"{s['reviewed']} / {s['frames']}"),
                ("Подтверждено", st["positive"]),
                ("Из них вручную", s["manual"]),
                ("Отклонено", st["negative"]),
            ]
            for label, (name, value) in zip(self.cards, metrics):
                label.setText(
                    f'<span style="color:#aec2da">{name}</span><br><b style="font-size:22px;color:#66e2c6">{value}</b>'
                )
            self.cover.setRange(0, max(1, s["frames"]))
            self.cover.setValue(s["reviewed"])
            dist = "    ·    ".join(f"{k} × {v}" for k, v in s["classes"].most_common())
            self.distribution.setText(
                (dist or "Нет подтверждённых классов")
                + f"      |      Без решений {st['empty']}     Ошибки файлов {st['issue']}     Конфликты {st['conflict']}"
            )
            self.code.blockSignals(True)
            self.code.clear()
            self.code.addItem("Все классы", "")
            for key in sorted(s["classes"]):
                self.code.addItem(key, key)
            self.code.blockSignals(False)
            self.busy(None)

        extra = list(self.w.known_files) if self.extra.isChecked() else []
        self.w.submit(
            collect,
            (self.w.archive_db, self.w.data_dir, extra, self.stop, self.progress),
            loaded,
            self.failed,
            background=True,
        )

    def filter(self, *args):
        term = self.query.text().casefold().strip()
        state, code, mode = [
            b.currentData() for b in (self.state, self.code, self.origin)
        ]
        link = self.link.currentIndex()
        items = [
            r
            for r in self.rows
            if (not term or term in r["text"])
            and (not state or r["status"] == state)
            and (not mode or r["mode"] == mode)
            and (
                not code
                or (r["status"] == "positive" and (r["code"] or "Без класса") == code)
            )
            and (
                True,
                r["linked"],
                not r["linked"],
                r["result"].casefold() == "ремонт",
                r["result"].casefold() == "годен",
            )[link]
        ]
        items.sort(key=lambda r: r["status"] == "empty")
        self.model.beginResetModel()
        self.model.rows = items
        self.model.endResetModel()
        count = sum(map(eligible, items))
        self.export.setEnabled(bool(count and not self.task))
        self.export.setText(f"Экспорт выборки  ·  {count}")
        self.message.setText(
            f"Строк в выборке {len(items)}    ·    Сводка вверху по всему списку."
            if self.rows
            else "Нет данных. Откройте «Архив РК» и просканируйте папку DCM."
        )
        if items:
            self.grid.selectRow(0)
        else:
            self.show_row()

    def current(self):
        i = self.grid.currentIndex().row()
        if 0 <= i < len(self.model.rows):
            return self.model.rows[i]

    def show_row(self, *args):
        self.generation += 1
        gen = self.generation
        r = self.current()
        self.image.clear()
        self.info.clear()
        self.open_btn.setEnabled(bool(r and r["exposure"] and not self.task))
        if not r:
            return
        text = f"{r['name']}   ·   № {r['exposure'] or '—'}\n{r['report']}   {r['result']}\n{r['warning']}"
        if r["box"]:
            text += "\nРамка  " + str(r["box"])
        if r["status"] == "negative":
            text += "\nОтклонена только эта подсказка."
        self.info.setText(text)
        if not r["exposure"]:
            return
        self.image.setText("Загрузка…")

        def ready(img):
            if self.alive and gen == self.generation:
                self.image.setPixmap(QPixmap.fromImage(dv.qimage_gray(img)))

        def fail(msg):
            if self.alive and gen == self.generation:
                self.image.setText("Снимок недоступен")
                self.info.setText(msg)
                self.open_btn.setEnabled(False)

        def start():
            if self.alive and gen == self.generation:
                self.w.submit(preview, (r,), ready, fail, background=True)

        QTimer.singleShot(100, start)

    def jump(self, *args):
        r = self.current()
        if self.task or not r or not r["exposure"]:
            return
        try:
            dv.verify_source(r["path"], r["stamp"])
        except Exception as exc:
            self.failed(str(exc))
            return
        self.target = r
        self.accept()

    def save(self):
        if self.task:
            return
        if self.delay.isActive():
            self.delay.stop()
            self.filter()
        if not self.export.isEnabled():
            return
        if (
            QMessageBox.question(
                self,
                "Локальная выборка",
                "Сохранить фрагменты исходных пикселей с окружением и manifest.json? "
                "На них могут быть маркировки. Войдут подтверждённые классы и отклонённые подсказки из всей выборки. "
                "Дубли одной рамки в копиях DCM объединяются. Проверьте разметку перед обучением.",
            )
            != QMessageBox.Yes
        ):
            return
        folder = QFileDialog.getExistingDirectory(self, "Куда сохранить новую папку")
        if not folder:
            return
        self.busy("Сохранение")

        def done(result):
            if self.alive:
                self.busy(None)
                self.message.setText(f"Сохранено {result[1]} фрагментов в {result[0]}")

        self.w.submit(
            export_samples,
            (folder, self.model.rows, self.stop, self.progress),
            done,
            self.failed,
            background=True,
        )
