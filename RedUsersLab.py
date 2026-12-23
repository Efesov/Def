"""RedUsersLab 1.5.5.4 · исправление ручной привязки DCM. Archive extension for the unchanged 1.5.0 viewer."""

import sys, os, re, math, hashlib, json, sqlite3, threading, tempfile, queue
from pathlib import Path
from datetime import date, datetime
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, QUrl
from PySide6.QtGui import QPainter, QColor, QShortcut, QKeySequence, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QProgressBar,
    QPlainTextEdit,
)
import DefectVision as engine

VERSION = engine.VERSION = "1.5.4.9"
APP_NAME = "RedUsersLab"
PAGE_SIZE = 200
time_now = engine.now
file_signature = engine.file_stamp


def normalized_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def clean_text(x):
    if x is None:
        return ""
    if isinstance(x, date):
        return x.strftime("%d.%m.%Y")
    if isinstance(x, float):
        if not math.isfinite(x):
            return ""
        return str(int(x)) if x.is_integer() else str(x).replace(".", ",")
    return str(x).strip()


def normalize_text(x):
    return clean_text(x).upper().replace("Ё", "Е")


def report_key(x):
    text = normalize_text(x).translate(str.maketrans("ТПИРК–—", "TPIPK--"))
    m = re.fullmatch(r"TPI[-_]?PK[-_]?([0-9]+)", re.sub(r"\s+", "", text))
    return "TPI-PK-" + m[1] if m else ""


def file_report_key(stem):
    # Numeric stems also require an acquisition date match. Preserve leading zeros.
    if re.fullmatch(r"[0-9]{4,}", stem):
        return "TPI-PK-" + stem
    return report_key(stem)


def defect_summary(x):
    t = clean_text(x)
    return dict(
        dno=int(t.upper() == "ДНО"),
        accepted_marks=t.count("<"),
        rejected_marks=t.count(">"),
        intervals=len(re.findall(r"\(\s*\d+\s*[-–—]\s*\d+\s*\)", t)),
    )


def database_connect(path):
    db = sqlite3.connect(str(path), timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def initialize_database(path):
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with closing(database_connect(path)) as db:
        db.executescript("""
  PRAGMA journal_mode=WAL;
  CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY,value TEXT NOT NULL);
  CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,name TEXT,report_key TEXT,size INTEGER,mtime INTEGER,search_text TEXT);
  CREATE INDEX IF NOT EXISTS idx_file_key ON files(report_key);
  CREATE INDEX IF NOT EXISTS idx_name ON files(name);
  CREATE TABLE IF NOT EXISTS journal(
  id TEXT PRIMARY KEY,row_number INTEGER,report TEXT,report_key TEXT,control_date TEXT,
  contractor TEXT,drawing TEXT,line TEXT,joint TEXT,material TEXT,welder TEXT,category TEXT,
  dimension TEXT,diameter TEXT,thickness TEXT,result TEXT,result_key TEXT,status TEXT,
  defects TEXT,exposures TEXT,notes TEXT,dno INTEGER,accepted_marks INTEGER,
  rejected_marks INTEGER,intervals INTEGER,search_text TEXT,original_row TEXT);
  CREATE INDEX IF NOT EXISTS idx_journal_key ON journal(report_key);
  CREATE INDEX IF NOT EXISTS idx_journal_result ON journal(result_key);
  CREATE INDEX IF NOT EXISTS idx_number ON journal(row_number);
  CREATE TABLE IF NOT EXISTS auto_block(report_key TEXT PRIMARY KEY);
  CREATE TABLE IF NOT EXISTS match_notes(journal_id TEXT PRIMARY KEY,reason TEXT);
  CREATE TABLE IF NOT EXISTS archive_meta(path TEXT PRIMARY KEY,size INTEGER,mtime INTEGER,frames INTEGER,acquired TEXT);
  CREATE TABLE IF NOT EXISTS links(journal_id TEXT PRIMARY KEY,path TEXT NOT NULL UNIQUE,
  size INTEGER,mtime INTEGER,confirmed TEXT);
  """)


def read_setting(db, key, default=""):
    r = db.execute("SELECT value FROM settings WHERE name=?", (key,)).fetchone()
    return r[0] if r else default


def save_setting(db, key, value):
    db.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, str(value)))


class OperationCancelled(Exception):
    pass


def checkpoint(cancel):
    if cancel and cancel.is_set():
        raise OperationCancelled()


def archive_metadata(db, f):
    """Check acquisition date when available, without decoding pixels."""
    stamp = (f["size"], f["mtime"])
    path = f["path"]
    engine.verify_source(path, stamp)
    cached = db.execute(
        "SELECT frames,acquired FROM archive_meta WHERE path=? AND size=? AND mtime=?",
        (path, *stamp),
    ).fetchone()
    if cached:
        return tuple(cached)
    frames = engine.build_index(path, [])
    acquired = ""
    if frames[0]["kind"] == "dissoft":
        with open(path, "rb") as src:
            header = src.read(min(frames[0]["offset"], 65536))
        # Explicit VR little endian, Acquisition Date (0008,0022).
        values = re.findall(rb"\x08\x00\x22\x00DA[\x08\x0a]\x00([0-9]{8})", header)
        if len(values) == 1:
            acquired = datetime.strptime(values[0].decode(), "%Y%m%d").strftime(
                "%d.%m.%Y"
            )
    engine.verify_source(path, stamp)
    db.execute(
        "INSERT OR REPLACE INTO archive_meta VALUES(?,?,?,?,?)",
        (path, *stamp, len(frames), acquired),
    )
    return len(frames), acquired


def match_archive(db, progress, cancel):
    # NULL means computed link. Existing manual timestamps are preserved.
    db.execute("DELETE FROM links WHERE confirmed IS NULL")
    db.execute("DELETE FROM match_notes")
    db.execute("DELETE FROM archive_meta WHERE path NOT IN (SELECT path FROM files)")
    pairs = db.execute("""
        WITH jkeys AS (SELECT report_key, count(*) n FROM journal
                       WHERE report_key<>'' GROUP BY report_key),
             fkeys AS (SELECT report_key, count(*) n FROM files
                       WHERE report_key<>'' GROUP BY report_key)
        SELECT j.id,j.report_key,j.exposures,j.control_date,f.path,f.size,f.mtime,f.name,
               b.report_key blocked,l.path occupied
        FROM journal j JOIN jkeys jk ON jk.report_key=j.report_key AND jk.n=1
        JOIN fkeys fk ON fk.report_key=j.report_key AND fk.n=1
        JOIN files f ON f.report_key=j.report_key
        LEFT JOIN auto_block b ON b.report_key=j.report_key
        LEFT JOIN links l ON l.path=f.path
        WHERE NOT EXISTS (SELECT 1 FROM links m WHERE m.journal_id=j.id)
    """).fetchall()
    linked = 0
    for i, f in enumerate(pairs):
        checkpoint(cancel)
        if not i % 25:
            progress(i, len(pairs), "Сверка DCM и журнала")
        why = ""
        if f["blocked"]:
            why = "Связь снята вручную"
        elif f["occupied"]:
            why = "Файл уже привязан вручную"
        else:
            try:
                count, acquired = archive_metadata(db, f)
            except (sqlite3.Error, MemoryError):
                raise
            except Exception as exc:
                why = "Проверьте DCM: " + str(exc)[:120]
            else:
                v = f["exposures"]
                day = f["control_date"]
                if v and (not v.isdecimal() or len(v) > 6 or int(v) != count):
                    why = f"Экспозиции: журнал {v}, DCM {count}"
                elif acquired and day and acquired != day:
                    why = f"Дата: журнал {day}, DCM {acquired}"
                elif Path(f["name"]).stem.isdecimal() and not (acquired and day):
                    why = "Для числового имени нужна совпадающая дата"
        if why:
            db.execute("INSERT INTO match_notes VALUES(?,?)", (f["id"], why))
        else:
            db.execute(
                "INSERT INTO links VALUES(?,?,?,?,NULL)",
                (f["id"], f["path"], f["size"], f["mtime"]),
            )
            linked += 1
    checkpoint(cancel)
    save_setting(db, "auto_match_v1", "1")
    return f"Автосвязей: {linked}. Без связи при совпадении номера: " + str(
        db.execute("""
        SELECT count(*) FROM journal j WHERE report_key<>'' AND EXISTS
        (SELECT 1 FROM files f WHERE f.report_key=j.report_key)
        AND NOT EXISTS(SELECT 1 FROM links l WHERE l.journal_id=j.id)""").fetchone()[0]
    )


def refresh_matches(db_path, progress, cancel):
    with closing(database_connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        return match_archive(db, progress, cancel)


def archive_roots(db):
    value = read_setting(db, "archive_roots")
    if value:
        return json.loads(value)
    old = read_setting(db, "archive_folder")
    return [old] if old else []


class FolderList(QListWidget):
    def __init__(self):
        super().__init__()
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)

    def append_paths(self, paths):
        seen = {os.path.normcase(p) for p in self.values()}
        for p in paths:
            p = os.path.abspath(p)
            key = os.path.normcase(p)
            if key not in seen:
                self.addItem(p)
                self.item(self.count() - 1).setToolTip(p)
                seen.add(key)

    def values(self):
        return [self.item(i).text() for i in range(self.count())]

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        self.append_paths(
            u.toLocalFile()
            for u in event.mimeData().urls()
            if u.isLocalFile() and os.path.isdir(u.toLocalFile())
        )
        event.acceptProposedAction()


class FolderDialog(QDialog):
    def __init__(self, parent, roots, title, action, archive=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(685, 385)
        layout = QVBoxLayout(self)
        heading = QLabel("Папки DCM    /    Включая все вложенные папки")
        heading.setStyleSheet("font-size:17px;font-weight:bold;color:#63e2c6")
        layout.addWidget(heading)
        layout.addWidget(
            QLabel(
                "Перетащите папки из Проводника или добавляйте их по одной. Только .dcm в любом регистре."
            )
        )
        self.paths = FolderList()
        self.paths.append_paths(roots)
        layout.addWidget(self.paths)
        if archive:
            hint = QLabel(
                "Индекс будет обновлён по этому списку. Связи с отсутствующими и изменёнными файлами будут удалены. Исходные DCM и карточки сохранятся."
            )
            hint.setWordWrap(True)
            layout.addWidget(hint)
        row = QHBoxLayout()
        layout.addLayout(row)
        for text, callback in [
            ("+ Добавить папку", self.pick),
            ("Убрать", self.remove),
            ("Очистить список", self.paths.clear),
            ("Отмена", self.reject),
            (action, self.accept),
        ]:
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(callback)
            if text == action:
                b.setStyleSheet("background:#176859;color:white;font-weight:bold")
            row.addWidget(b)
        row.insertStretch(3, 1)

    def pick(self):
        roots = self.paths.values()
        p = QFileDialog.getExistingDirectory(
            self, "Добавить папку DCM", os.path.dirname(roots[-1]) if roots else ""
        )
        if p:
            self.paths.append_paths([p])

    def remove(self):
        for i in sorted(
            (idx.row() for idx in self.paths.selectedIndexes()), reverse=True
        ):
            self.paths.takeItem(i)

    def accept(self):
        if self.paths.count():
            super().accept()
        else:
            QMessageBox.information(self, APP_NAME, "Добавьте хотя бы одну папку.")


def choose_roots(parent, roots, title, action, archive=False):
    d = FolderDialog(parent, roots, title, action, archive)
    result = d.paths.values() if d.exec() else []
    d.deleteLater()
    return result


def discover_dcm(folders, progress=None, cancel=None, strict=True):
    """Return canonical roots, file stamps and skip count. No pixel decoding."""
    if isinstance(folders, (str, os.PathLike)):
        folders = [folders]
    roots = {}
    seen = set()
    records = {}
    skipped = 0
    for folder in folders:
        checkpoint(cancel)
        root = str(Path(folder).resolve(strict=True))
        if not os.path.isdir(root):
            raise NotADirectoryError(root)
        roots[os.path.normcase(root)] = root
    if not roots:
        raise ValueError("Не выбраны папки")
    pending = list(roots.values())
    while pending:
        checkpoint(cancel)
        folder = pending.pop()
        key = os.path.normcase(folder)
        if key in seen:
            continue
        seen.add(key)
        if progress and (len(seen) == 1 or len(seen) % 100 == 0):
            progress(0, 0, f"Папок: {len(seen)} · DCM: {len(records)}")
        try:
            with os.scandir(folder) as entries:
                for e in entries:
                    checkpoint(cancel)
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if e.is_symlink() or (
                                os.name == "nt"
                                and e.stat(follow_symlinks=False).st_file_attributes
                                & 0x400
                            ):
                                continue
                            # Ignore bundled test datasets when a parent drive is selected.
                            parts = tuple(v.casefold() for v in Path(e.path).parts)
                            if parts[-3:] == ("pydicom", "data", "test_files") and (
                                "_internal" in parts or "site-packages" in parts
                            ):
                                skipped += 1
                                continue
                            pending.append(e.path)
                            continue
                        if not e.name.lower().endswith(".dcm") or len(e.name) <= 4:
                            continue
                        if not e.is_file(follow_symlinks=False) or e.is_symlink():
                            skipped += 1
                            continue
                        st = e.stat(follow_symlinks=False)
                        if st.st_size <= 0 or (
                            os.name == "nt" and st.st_file_attributes & 0x400
                        ):
                            skipped += 1
                            continue
                        records[e.path] = (st.st_size, st.st_mtime_ns)
                        if progress and len(records) % 500 == 0:
                            progress(0, 0, f"Папок: {len(seen)} · DCM: {len(records)}")
                    except OSError:
                        if strict:
                            raise
                        skipped += 1
        except OSError:
            if strict:
                raise
            skipped += 1
    checkpoint(cancel)
    return list(roots.values()), records, skipped


def scan_archive(db_path, folder, progress, cancel):
    try:
        roots, files, skipped = discover_dcm(folder, progress, cancel)
    except OSError as exc:
        raise ValueError(f"Ошибка доступа. Прежний индекс сохранён.\n{exc}") from exc
    records = {}
    for path, (size, stamp) in files.items():
        checkpoint(cancel)
        key = os.path.normcase(path)
        name = os.path.basename(path)
        records[key] = (
            key,
            name,
            file_report_key(name[:-4]),
            size,
            stamp,
            normalize_text(name),
        )
    if not records:
        raise ValueError("Нет доступных DCM. Индекс сохранён.")
    with closing(database_connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        # Keep explicitly confirmed external files unless missing or modified.
        for saved in db.execute(
            "SELECT f.* FROM files f JOIN links l ON f.path=l.path "
            "WHERE l.confirmed IS NOT NULL AND l.size=f.size AND l.mtime=f.mtime"
        ):
            key = saved["path"]
            if key in records or not key.lower().endswith(".dcm"):
                continue
            try:
                if engine.file_stamp(key) == (saved["size"], saved["mtime"]):
                    records[key] = tuple(saved)
            except FileNotFoundError:
                continue
        db.execute("DELETE FROM files")
        rows = list(records.values())
        for i in range(0, len(rows), 500):
            checkpoint(cancel)
            db.executemany("INSERT INTO files VALUES(?,?,?,?,?,?)", rows[i : i + 500])
            progress(min(i + 500, len(rows)), len(rows), "Сохранение индекса")
        db.execute(
            """DELETE FROM links WHERE NOT EXISTS
  (SELECT 1 FROM files f WHERE f.path=links.path AND f.size=links.size AND f.mtime=links.mtime)"""
        )
        summary = match_archive(db, progress, cancel)
        save_setting(db, "archive_folder", roots[0])
        save_setting(db, "archive_roots", json.dumps(roots, ensure_ascii=False))
        save_setting(db, "archive_updated", time_now())
        checkpoint(cancel)
    return f"В индексе {len(rows)} DCM. Пропущено {skipped}. {summary}"


def workbook_sheets(path):
    with closing(
        load_workbook(path, read_only=True, data_only=True, keep_links=False)
    ) as book:
        return [s.title for s in book.worksheets]


def convert_excel_row(values, number, source, sheet):
    c = ([clean_text(x) for x in values] + [""] * 26)[:26]
    line, joint, result, report, u = c[5], c[9], c[17], c[18], c[20]
    if re.search("ЗАКЛЮЧЕН|НОМЕР", normalize_text(report)):
        return
    if normalize_text(line) in ("ЛИНИЯ", "№ ЛИНИИ") or normalize_text(joint) in (
        "СТЫК",
        "№ СТЫКА",
    ):
        return
    if not report and not (line and joint and (result or u)):
        return
    # Preserve A:Z layout for existing archives. AF is only used by the RK macro.
    extra = clean_text(values[31]) if len(values) >= 32 else ""
    original = json.dumps(c + ([""] * 5 + [extra] if extra else []), ensure_ascii=False)
    identity = f"{normalized_path(source)}|{sheet}|{number}|{original}"
    key = hashlib.sha256(identity.encode()).hexdigest()
    return (
        key,
        number,
        report,
        report_key(report),
        c[2],
        c[1],
        c[3],
        line,
        joint,
        c[6],
        c[7],
        c[8],
        c[10],
        c[13] or c[11],
        c[14],
        result,
        normalize_text(result),
        c[19],
        u,
        c[21],
        c[22],
        *defect_summary(u).values(),
        normalize_text(" | ".join(c)),
        original,
    )


def import_excel(db_path, path, sheet, progress, cancel):
    path = Path(path).resolve()
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Выберите XLSX")
    stamp = file_signature(path)
    with (
        closing(
            load_workbook(path, read_only=True, data_only=True, keep_links=False)
        ) as book,
        closing(database_connect(db_path)) as db,
        db,
    ):
        ws = book[sheet]
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM journal")
        count = recognized = 0
        insert = "INSERT INTO journal VALUES(" + ",".join(["?"] * 27) + ")"
        for i, values in enumerate(ws.iter_rows(max_col=32, values_only=True), 1):
            checkpoint(cancel)
            row = convert_excel_row(values, i, path, sheet)
            if row:
                db.execute(insert, row)
                count += 1
                recognized += bool(row[3])
            if i % 100 == 0:
                progress(i, ws.max_row or 0, f"Строк обработано: {i}")
        if not recognized:
            raise ValueError(
                "В S нет номеров TPI-РК-… Проверьте лист и столбцы A–Z. Прежний журнал сохранён."
            )
        db.execute("DELETE FROM links WHERE journal_id NOT IN (SELECT id FROM journal)")
        summary = match_archive(db, progress, cancel)
        save_setting(db, "excel_path", path)
        save_setting(db, "excel_sheet", sheet)
        save_setting(db, "excel_updated", time_now())
        engine.verify_source(path, stamp)
        checkpoint(cancel)
    return f"Лист «{sheet}». Импортировано {count}, распознано номеров {recognized}. {summary}"


HEADERS = "№|Подрядчик|Дата контроля|№ чертежа|Сцепка|№ линии|Материал|Клеймо|Категория|№ стыка|Типоразмер|L|M|N|O|Тип соединения|Способ сварки|Результат|№ заключения|Статус|Обнаруженные дефекты|Количество|Примечание|Вид контроля|Плёнка / цифра|Реестр|Связанный DCM".split(
    "|"
)


def write_excel_export(rows, target, cancel=None):
    target = Path(target)
    if target.suffix.lower() != ".xlsx" or target.exists():
        raise ValueError("Выберите новое имя XLSX. Существующие файлы защищены.")
    book = Workbook(write_only=True)
    page = book.create_sheet("Архив РК")
    page.freeze_panes = "A2"
    header = []
    for title in HEADERS:
        cell = WriteOnlyCell(page, value=title)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="8B2020")
        header.append(cell)
    page.append(header)
    count = 0
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp) / "export.xlsx"
        try:
            for row in rows:
                checkpoint(cancel)
                cells = []
                for val in json.loads(row["original_row"])[:26] + [
                    row["linked_path"] or ""
                ]:
                    cell = WriteOnlyCell(page, value=str(val))
                    cell.data_type = "s"
                    cells.append(cell)
                page.append(cells)
                count += 1
        finally:
            book.save(out)
            book.close()
        checkpoint(cancel)
        # Exclusive creation also protects files created during the export.
        import shutil

        with target.open("xb") as dest:
            try:
                with out.open("rb") as src:
                    shutil.copyfileobj(src, dest)
                dest.flush()
                checkpoint(cancel)
            except BaseException:
                dest.close()
                target.unlink(missing_ok=True)
                raise
    return count


class MeasurementCanvas(engine.ImageCanvas):
    measurement_scale = 0.0
    show_measurements = True

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.image is None or not self.lines or not self.show_measurements:
            return
        p = QPainter(self)
        try:
            self.apply_transform(p)
            transform = p.worldTransform()
            p.resetTransform()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for i, (x, y, a, b) in enumerate(self.lines, 1):
                start = transform.map(QPointF(x, y))
                end = transform.map(QPointF(a, b))
                center = (start + end) * 0.5
                distance = math.hypot(a - x, b - y)
                unit = (
                    f"{distance*self.measurement_scale:.3f} мм"
                    if self.measurement_scale > 0
                    else f"{distance:.2f} px"
                )
                text = f"{i}: {unit}".replace(".", ",")
                w = p.fontMetrics().horizontalAdvance(text) + 16
                h = p.fontMetrics().height() + 8
                rect = QRectF(center.x() - w / 2, center.y() - h - 5, w, h)
                if rect.top() < 0:
                    rect.moveTop(center.y() + 5)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#45f4e4"))
                for point in (start, end):
                    p.drawEllipse(point, 3.0, 3.0)
                p.setBrush(QColor(5, 16, 22, 225))
                p.drawRoundedRect(rect, 5, 5)
                p.setPen(QColor("#65fff0"))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        finally:
            p.end()


engine.ImageCanvas = MeasurementCanvas


def ask(parent, text):
    box = QMessageBox(parent)
    box.setWindowTitle(APP_NAME)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    box.setStandardButtons(
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
    )
    box.setDefaultButton(QMessageBox.StandardButton.No)
    return box.exec() == QMessageBox.StandardButton.Yes


def stats(db):
    r = db.execute(
        """SELECT count(*),sum(result_key='ГОДЕН'),sum(result_key='РЕМОНТ'),sum(dno),sum(rejected_marks>0),
 (SELECT count(*) FROM files),(SELECT count(*) FROM links) FROM journal"""
    ).fetchone()
    return "    ·    ".join(
        f"{name}: {n or 0}"
        for name, n in zip(
            ("Журнал", "Годен", "Ремонт", "ДНО", "Со знаком >", "DCM", "Связано"), r
        )
    )


class ArchiveDialog(QDialog):
    def __init__(self, parent, db_path):
        super().__init__(parent)
        self.db_path = db_path
        initialize_database(db_path)
        self.db = database_connect(db_path)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.cancel = threading.Event()
        self.messages = queue.Queue()
        self.future = self.requested_open = None
        self.page = 0
        self.rows = []
        self.setWindowTitle("RedUsersLab — Архив радиографического контроля")
        self.resize(1340, 800)
        layout = QVBoxLayout(self)

        def bar():
            b = QHBoxLayout()
            layout.addLayout(b)
            return b

        def button(b, text, fn):
            widget = QPushButton(text)
            widget.clicked.connect(lambda: self.guard(fn))
            b.addWidget(widget)
            return widget

        title = QLabel("АРХИВ РАДИОГРАФИЧЕСКОГО КОНТРОЛЯ")
        title.setStyleSheet("font-size:18px;font-weight:bold;padding:6px")
        layout.addWidget(title)
        b = bar()
        self.scan = button(b, "Сканировать DCM", self.choose_archive)
        self.excel = button(b, "Импорт XLSX", self.choose_excel)
        self.rematch = button(
            b, "Сверить связи", lambda: self.start(refresh_matches, self.db_path)
        )
        self.export = button(b, "Экспорт XLSX", self.export_excel)
        from MacroRK import show_history
        import SmartVerify
        self.verify_button = button(b, "SMART VERIFY", lambda: SmartVerify.launch(self))
        self.verify_button.setToolTip("Выделите две строки через Ctrl или проверьте весь архив")
        self.history_button = button(b, "Реестр РК", lambda: show_history(self))
        self.stop = button(b, "Остановить", self.cancel.set)
        self.stats_label = QLabel()
        self.stats_label.setStyleSheet(
            "background:#233142;padding:10px;font-weight:bold"
        )
        self.sources = QLabel()
        for widget in [self.stats_label, self.sources]:
            widget.setTextFormat(Qt.TextFormat.PlainText)
            widget.setWordWrap(True)
            layout.addWidget(widget)
        b = bar()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Заключение, линия, стык, клеймо, дефект…")
        b.addWidget(self.search, 1)
        self.mode = QComboBox()
        self.mode.addItems(["Журнал Excel", "Все DCM", "DCM без связи"])
        self.result_filter = QComboBox()
        self.result_filter.addItems(
            [
                "Все результаты",
                "Годен",
                "Ремонт",
                "ДНО",
                "Есть знак >",
                "Есть знак <",
                "Со связью",
                "Без связи",
                "Есть кандидат по номеру",
                "Повтор номера в журнале",
                "Без результата",
                "Пустой столбец U",
                "Автосвязи",
                "Связаны вручную",
                "Требуют сверки",
            ]
        )
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.timeout.connect(self.reset_page)
        self.search.textChanged.connect(lambda: self.search_timer.start(250))
        for combo in [self.mode, self.result_filter]:
            b.addWidget(combo)
            combo.currentIndexChanged.connect(self.reset_page)
        button(b, "Сброс", self.reset)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet(
            "QTableWidget{background:#10151b;alternate-background-color:#171e27;gridline-color:#2e3846;selection-background-color:#12655f;selection-color:white} QHeaderView::section{background:#293442;padding:6px}"
        )
        self.table.currentCellChanged.connect(self.show_details)
        self.table.cellDoubleClicked.connect(lambda: self.guard(self.open_selected))
        layout.addWidget(self.table, 1)
        b = bar()
        self.prev = button(b, "◀ Назад", lambda: self.step(-1))
        self.page_label = QLabel()
        b.addWidget(self.page_label)
        self.next = button(b, "Вперёд ▶", lambda: self.step(1))
        b.addStretch()
        self.selection_hint = QLabel()
        self.selection_hint.setStyleSheet("color:#73daca")
        b.addWidget(self.selection_hint)
        self.selection_clear = button(b, "Снять выделение", self.table.clearSelection)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(115)
        layout.addWidget(self.details)
        b = bar()
        self.open_btn = button(b, "Открыть DCM", self.open_selected)
        self.actions = [
            button(b, "Макрос РК", self.run_rk),
            button(b, "Подтвердить соответствие", lambda: self.link(False)),
            button(b, "Связать вручную", lambda: self.link(True)),
            button(b, "С открытым DCM", lambda: self.link(True, current=True)),
            button(b, "Удалить связь", self.unlink),
            button(
                b,
                "Копировать U",
                lambda: QApplication.clipboard().setText(self.selected()["defects"]),
            ),
        ]
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.status = QLabel(
            "Автосвязь по номеру. Маркировку стыка на снимке программа не читает."
        )
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(120)
        self.refresh_all()
        if (
            not read_setting(self.db, "auto_match_v1")
            and read_setting(self.db, "excel_path")
            and read_setting(self.db, "archive_folder")
        ):
            self.start(refresh_matches, self.db_path)

    def guard(self, fn):
        try:
            fn()
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, str(exc))

    def choose_archive(self):
        roots = choose_roots(
            self, archive_roots(self.db), "Архив РК · Папки DCM", "Сканировать", True
        )
        if roots:
            self.start(scan_archive, self.db_path, roots)

    def choose_excel(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Журнал", read_setting(self.db, "excel_path"), "Excel (*.xlsx)"
        )
        if not path:
            return
        names = workbook_sheets(path)
        if not names:
            raise ValueError("Нет листов")
        sheet, ok = (
            (names[0], True)
            if len(names) == 1
            else QInputDialog.getItem(
                self,
                APP_NAME,
                "Лист",
                names,
                next((i for i, n in enumerate(names) if normalize_text(n) == "РК"), 0),
                False,
            )
        )
        if ok and ask(
            self,
            f"Заменить журнал данными листа «{sheet}»?\nF — линия, J — стык, R — результат, S — заключение, U — дефекты.\nОднозначные пары будут связаны автоматически. Ручные связи изменённых строк могут быть сброшены.",
        ):
            self.start(import_excel, self.db_path, path, sheet)

    def start(self, fn, *args):
        if self.future:
            return
        self.cancel.clear()
        self.status.setText("Выполняется операция…")
        self.progress.setRange(0, 0)
        self.future = self.executor.submit(
            fn, *args, lambda *msg: self.messages.put(msg), self.cancel
        )
        self.controls()

    def controls(self):
        free = self.future is None
        journal = self.mode.currentIndex() == 0
        self.progress.setVisible(not free)
        self.stop.setEnabled(not free)
        self.rematch.setEnabled(free)
        self.verify_button.setEnabled(free)
        self.scan.setEnabled(free)
        self.excel.setEnabled(free)
        self.result_filter.setEnabled(journal)
        self.export.setEnabled(free and journal and bool(self.rows))
        self.selection_changed()

    def picked_indices(self):
        return sorted(
            {
                i
                for rect in self.table.selectedRanges()
                for i in range(rect.topRow(), rect.bottomRow() + 1)
                if 0 <= i < len(self.rows)
            }
        )

    def selection_changed(self):
        journal = self.mode.currentIndex() == 0
        count = len(self.picked_indices())
        free = self.future is None
        self.selection_hint.setVisible(journal)
        self.selection_clear.setVisible(journal)
        self.selection_hint.setText(
            f"Строк на странице выбрано {count}   •   Мышь — область   •   Ctrl — добавить   •   Shift — диапазон"
        )
        self.actions[0].setText(f"Макрос РК  ·  {count}" if count else "Макрос РК")
        self.actions[0].setEnabled(free and journal and count > 0)
        self.open_btn.setEnabled(free and count == 1)
        for w in self.actions[1:]:
            w.setEnabled(free and journal and count == 1)
        self.show_details()

    def poll(self):
        while not self.messages.empty():
            n, total, msg = self.messages.get_nowait()
            self.progress.setRange(0, total)
            self.progress.setValue(n)
            self.status.setText(msg)
        if self.future is None or not self.future.done():
            return
        task, self.future = self.future, None
        try:
            self.status.setText(task.result())
            self.page = 0
            self.refresh_all()
        except OperationCancelled:
            self.status.setText("Операция отменена. Данные сохранены.")
        except Exception as exc:
            self.status.setText("Ошибка операции")
            QMessageBox.critical(self, APP_NAME, str(exc))
        finally:
            self.controls()

    def reset(self):
        self.search.clear()
        self.result_filter.setCurrentIndex(0)
        self.mode.setCurrentIndex(0)
        self.reset_page()

    def reset_page(self):
        self.page = 0
        self.refresh_table()

    def step(self, delta):
        self.page += delta
        self.refresh_table()

    def refresh_all(self):
        self.stats_label.setText(stats(self.db))
        roots = archive_roots(self.db)
        self.sources.setToolTip("\n".join(map(str, roots)))
        self.sources.setText(
            "Архив: "
            + (
                f"Папок: {len(roots)} · включая подпапки"
                if len(roots) > 1
                else read_setting(self.db, "archive_folder", "—")
            )
            + "\nЖурнал: "
            + read_setting(self.db, "excel_path", "—")
            + "   "
            + read_setting(self.db, "excel_sheet")
        )
        self.refresh_table()

    def query_parts(self):
        journal = self.mode.currentIndex() == 0
        where = []
        params = []
        if journal:
            source = " FROM journal j LEFT JOIN links l ON l.journal_id=j.id"
            fields = """j.*,l.confirmed AS manual_stamp,(SELECT reason FROM match_notes WHERE journal_id=j.id) AS note,l.path AS linked_path,l.size AS linked_size,l.mtime AS linked_mtime,
   (SELECT count(*) FROM files f WHERE j.report_key<>'' AND f.report_key=j.report_key) AS candidate_count,
   (SELECT count(*) FROM journal j2 WHERE j.report_key<>'' AND j2.report_key=j.report_key) AS journal_count"""
            filt = [
                "",
                "j.result_key='ГОДЕН'",
                "j.result_key='РЕМОНТ'",
                "j.dno=1",
                "j.rejected_marks>0",
                "j.accepted_marks>0",
                "l.path IS NOT NULL",
                "l.path IS NULL",
                "j.report_key<>'' AND EXISTS(SELECT 1 FROM files f WHERE f.report_key=j.report_key)",
                "j.report_key IN (SELECT report_key FROM journal WHERE report_key<>'' GROUP BY report_key HAVING COUNT(*)>1)",
                "j.result_key=''",
                "j.defects=''",
                "l.path IS NOT NULL AND l.confirmed IS NULL",
                "l.confirmed IS NOT NULL",
                "l.path IS NULL AND j.report_key<>'' AND EXISTS (SELECT 1 FROM files f WHERE f.report_key=j.report_key)",
            ][self.result_filter.currentIndex()]
            if filt:
                where.append(filt)
            order = " ORDER BY j.row_number DESC"
        else:
            source = " FROM files j LEFT JOIN links l ON l.path=j.path"
            fields = "j.*,l.journal_id,l.confirmed AS manual_stamp"
            order = " ORDER BY j.name,j.path"
            if self.mode.currentIndex() == 2:
                where.append("l.path IS NULL")
        term = normalize_text(self.search.text())
        if term:
            key = report_key(term)
            if key:
                where.append("(instr(j.search_text,?) OR j.report_key=?)")
                params.extend([term, key])
            else:
                for word in term.split():
                    where.append("instr(j.search_text,?)")
                    params.append(word)
        if where:
            source += " WHERE " + " AND ".join(where)
        return fields, source, order, params

    def refresh_table(self):
        fields, source, order, params = self.query_parts()
        total = self.db.execute("SELECT COUNT(*)" + source, params).fetchone()[0]
        last = max(0, (total - 1) // PAGE_SIZE)
        self.page = max(0, min(self.page, last))
        self.rows = self.db.execute(
            "SELECT " + fields + source + order + " LIMIT ? OFFSET ?",
            params + [PAGE_SIZE, self.page * PAGE_SIZE],
        ).fetchall()
        journal = self.mode.currentIndex() == 0
        headers = (
            "Строка|Заключение|Дата|Линия|Стык|Размер|Клеймо|Категория|Результат|DCM|Дефекты"
            if journal
            else "Имя DCM|МиБ|Связь|Путь"
        ).split("|")
        table = self.table
        table.blockSignals(True)
        table.setUpdatesEnabled(False)
        try:
            table.clear()
            table.clearSelection()
            table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectItems
                if journal
                else QAbstractItemView.SelectionBehavior.SelectRows
            )
            table.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection

            )
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            table.setRowCount(len(self.rows))
            for i, r in enumerate(self.rows):
                if journal:
                    status = (
                        ("Вручную" if r["manual_stamp"] else "Авто")
                        if r["linked_path"]
                        else ["Нет", "Кандидат", "Несколько"][
                            min(r["candidate_count"], 2)
                        ]
                    )
                    if r["journal_count"] > 1 and not r["linked_path"]:
                        status = "Повтор №"
                    if r["note"] and not r["linked_path"]:
                        status = (
                            "Снята" if r["note"] == "Связь снята вручную" else "Сверить"
                        )
                    values = [
                        r[k]
                        for k in "row_number report control_date line joint dimension welder category result".split()
                    ] + [status, r["defects"]]
                else:
                    values = [
                        r["name"],
                        f'{r["size"]/1048576:.2f}',
                        (
                            ("Вручную" if r["manual_stamp"] else "Авто")
                            if r["journal_id"]
                            else "Нет"
                        ),
                        r["path"],
                    ]
                for col, val in enumerate(values):
                    item = QTableWidgetItem(str(val))
                    if journal:
                        if (col == 8 and r["result_key"] == "РЕМОНТ") or (
                            col == 10 and r["rejected_marks"]
                        ):
                            item.setForeground(QColor("#ff7878"))
                        if (col == 8 and r["result_key"] == "ГОДЕН") or (
                            col == 9 and r["linked_path"]
                        ):
                            item.setForeground(QColor("#4ade80"))
                        if col == 9 and not r["linked_path"] and r["candidate_count"]:
                            item.setForeground(QColor("#fbbf24"))
                    table.setItem(i, col, item)
            for i, w in enumerate(
                [70, 155, 100, 145, 75, 105, 85, 90, 100, 125, 310]
                if journal
                else [250, 100, 160, 650]
            ):
                table.setColumnWidth(i, w)
            table.horizontalHeader().setStretchLastSection(True)
            if self.rows:
                table.setCurrentCell(0, 0)
        finally:
            table.blockSignals(False)
            table.setUpdatesEnabled(True)
        self.prev.setEnabled(self.page > 0)
        self.next.setEnabled(self.page < last)
        self.page_label.setText(
            f"Страница {self.page+1} / {last+1}    Найдено: {total}"
        )
        self.controls()
        self.show_details()

    def selected(self):
        picked = self.picked_indices()
        return self.rows[picked[0]] if len(picked) == 1 else None

    def show_details(self, *args):
        r = self.selected()
        if not r:
            picked = self.picked_indices()
            if self.mode.currentIndex():
                self.details.setPlainText("\n".join(self.rows[i]["path"] for i in picked))
                return
            self.details.setPlainText(
                "\n".join(
                    f"{self.rows[i]['report']}     •     {self.rows[i]['line']}     /     {self.rows[i]['joint']}     •     {self.rows[i]['result']}"
                    for i in picked
                )
            )
        elif self.mode.currentIndex():
            self.details.setPlainText(
                r["path"] + "\nПиксельные данные проверяются при открытии."
            )
        else:
            self.details.setPlainText(
                f"""Заключение {r['report']}     Линия {r['line']}     Стык {r['joint']}     Чертёж {r['drawing']}     Материал {r['material']}    Количество (V): {r['exposures'] or '—'}    Строк с этим №: {r['journal_count']}
U: {r['defects']}
Интервалов: {r['intervals']}     Знаков <: {r['accepted_marks']}     Знаков >: {r['rejected_marks']}
DCM: {r['linked_path'] or r['note'] or 'Нет связи'}"""
            )

    def candidate(self, r, manual=False, current=False):
        if manual:
            if current:
                viewer = self.parent()
                path = getattr(viewer, "path", None)
                if not path or getattr(viewer, "raw", None) is None:
                    raise ValueError("Откройте DCM и дождитесь появления изображения.")
                engine.verify_source(path, viewer.stamp)
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, "Выберите DCM", read_setting(self.db, "archive_folder"),
                    "DCM (*.dcm *.dcM *.dCm *.dCM *.Dcm *.DcM *.DCm *.DCM)",
                )
                if not path:
                    return
            src = Path(path).resolve(strict=True)
            if src.suffix.lower() != ".dcm" or not src.is_file():
                raise ValueError("Требуется файл .DCM")
            size, mtime = engine.file_stamp(src)
            if current and (size, mtime) != viewer.stamp:
                raise ValueError("Снимок изменён. Откройте его заново.")
            path = normalized_path(src)
            f = dict(path=path, name=src.name, report_key=file_report_key(src.stem),
                     size=size, mtime=mtime, search_text=normalize_text(src.name))
            # Inspect before the prompt. No changes to the archive on cancellation.
            with closing(sqlite3.connect(":memory:")) as tmp:
                tmp.execute("CREATE TABLE archive_meta(path PRIMARY KEY,size,mtime,frames,acquired)")
                n, day = archive_metadata(tmp, f)
            engine.verify_source(path, (size,mtime))
            problems = []
            if not f["report_key"] or f["report_key"] != r["report_key"]:
                problems.append("Номер в имени не распознан или отличается.")
            if day and r["control_date"] and day != r["control_date"]:
                problems.append("Различаются даты.")
            if r["exposures"] and str(n) != str(r["exposures"]):
                problems.append("Различается число экспозиций.")
            f.update(frames=n, acquired=day,
                     message=f"DCM от {day or '—'} · экспозиций {n} · в журнале {r['exposures'] or '—'}\n"
                     + ("ВНИМАНИЕ! " + " ".join(problems) + "\n" if problems else ""))
            return f
        rows = self.db.execute(
            "SELECT * FROM files WHERE report_key=? AND report_key<>'' ORDER BY name",
            (r["report_key"],),
        ).fetchall()
        if not rows:
            raise ValueError(
                "Нет совпадения в индексе. Проверьте папку или выберите файл вручную."
            )
        if len(rows) == 1:
            return rows[0]
        choices = {x["path"]: x for x in rows}
        path, ok = QInputDialog.getItem(
            self, APP_NAME, "Несколько кандидатов", list(choices), 0, False
        )
        if ok:
            return choices[path]

    def link(self, manual, current=False):
        r = self.selected()
        if self.mode.currentIndex() or not r:
            raise ValueError("Выберите одну строку журнала.")
        if r["journal_count"] > 1:
            same = self.db.execute(
                "SELECT row_number,line,joint FROM journal WHERE report_key=? ORDER BY row_number",
                (r["report_key"],),
            )
            items = "\n".join(
                f"Строка {n} · {line} · {joint}" for n, line, joint in same
            )
            if not ask(
                self,
                f"Повтор номера {r['report']} в журнале.\n{items}\nСверьте маркировку. Продолжить со строкой {r['row_number']}?",
            ):
                return
        f = self.candidate(r, manual, current)
        if not f:
            return
        if not ask(
            self,
            f"""Заключение {r['report']} от {r['control_date']}
Линия {r['line']}   Стык {r['joint']}
Файл {f['path']}
{f["message"] if manual else ""}Сверьте номер, линию и стык с маркировкой на снимке.
Прежняя связь: {r['linked_path'] or 'нет'}
Вы проверили снимок и подтверждаете соответствие?""",
        ):
            return
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            engine.verify_source(f["path"], (f["size"], f["mtime"]))
            if manual:
                previous = self.db.execute("SELECT path FROM links WHERE journal_id=?", (r["id"],)).fetchone()
                if (previous[0] if previous else None) != r["linked_path"]:
                    raise ValueError("Связь изменилась. Обновите список.")
                self.db.execute(
                    "INSERT INTO files(path,name,report_key,size,mtime,search_text) "
                    "VALUES(:path,:name,:report_key,:size,:mtime,:search_text) "
                    "ON CONFLICT(path) DO UPDATE SET size=excluded.size,mtime=excluded.mtime,"
                    "name=excluded.name,report_key=excluded.report_key,search_text=excluded.search_text", f)
                self.db.execute("INSERT OR REPLACE INTO archive_meta VALUES(?,?,?,?,?)",
                                (f["path"],f["size"],f["mtime"],f["frames"],f["acquired"]))
            if not self.db.execute(
                "SELECT 1 FROM files,journal WHERE files.path=? AND size=? AND mtime=? AND journal.id=?",
                (f["path"], f["size"], f["mtime"], r["id"]),
            ).fetchone():
                raise ValueError("Индекс изменился. Обновите список.")
            if self.db.execute(
                "SELECT 1 FROM links WHERE path=? AND journal_id<>?",
                (f["path"], r["id"]),
            ).fetchone():
                raise ValueError("Файл уже связан с другой строкой.")
            self.db.execute(
                "DELETE FROM auto_block WHERE report_key=?", (r["report_key"],)
            )
            self.db.execute("DELETE FROM match_notes WHERE journal_id=?", (r["id"],))
            self.db.execute("DELETE FROM links WHERE journal_id=?", (r["id"],))
            self.db.execute(
                "INSERT INTO links VALUES(?,?,?,?,?)",
                (r["id"], f["path"], f["size"], f["mtime"], time_now()),
            )
            if manual:
                match_archive(self.db, lambda *args: None, None)
        self.refresh_all()

    def unlink(self):
        r = self.selected()
        if r["linked_path"] and ask(
            self,
            "Удалить связь с "
            + r["linked_path"]
            + "? Автосвязь для этого номера отключится до ручной привязки.",
        ):
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute(
                    "DELETE FROM links WHERE journal_id=? AND path=?",
                    (r["id"], r["linked_path"]),
                )
                if (
                    self.db.execute("SELECT changes()").fetchone()[0]
                    and r["report_key"]
                ):
                    self.db.execute(
                        "INSERT OR IGNORE INTO auto_block VALUES(?)", (r["report_key"],)
                    )
                    self.db.execute(
                        "INSERT OR REPLACE INTO match_notes VALUES(?,?)",
                        (r["id"], "Связь снята вручную"),
                    )
            self.refresh_all()

    def run_rk(self):
        import MacroRK

        if self.mode.currentIndex() != 0:
            raise ValueError("Выберите журнал РК.")
        rows = [self.rows[i] for i in self.picked_indices()]
        if not rows:
            raise ValueError("Выделите ячейки журнала.")
        MacroRK.show(self, rows[0] if len(rows) == 1 else rows)

    def open_selected(self):
        if self.future:
            return
        r = self.selected()
        if not r:
            return
        if self.mode.currentIndex():
            path, stamp = r["path"], (r["size"], r["mtime"])
        elif r["linked_path"]:
            path, stamp = r["linked_path"], (r["linked_size"], r["linked_mtime"])
        else:
            f = self.candidate(r)
            if not f or not ask(
                self, "Открыть для проверки без подтверждения связи?\n" + f["path"]
            ):
                return
            path, stamp = f["path"], (f["size"], f["mtime"])
        engine.verify_source(path, stamp)
        self.requested_open = path
        self.accept()

    def export_excel(self):
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Все найденные строки в новый XLSX",
            str(Path.home() / datetime.now().strftime("Archive_%Y%m%d_%H%M%S.xlsx")),
            "Excel (*.xlsx)",
        )
        if not target:
            return
        fields, source, order, params = self.query_parts()

        def worker(progress, cancel):
            with closing(database_connect(self.db_path)) as db:

                def records():
                    for n, r in enumerate(
                        db.execute("SELECT " + fields + source + order, params), 1
                    ):
                        if n % 200 == 0:
                            progress(n, 0, f"Экспорт: {n}")
                        if r["linked_path"]:
                            engine.verify_source(
                                r["linked_path"], (r["linked_size"], r["linked_mtime"])
                            )
                        yield r

                count = write_excel_export(records(), target, cancel)
                return f"Экспортировано {count} строк в {target}"

        self.start(worker)

    def reject(self):
        if self.future:
            self.status.setText("Дождитесь завершения или нажмите «Остановить».")
        else:
            super().reject()

    def closeEvent(self, event):
        if self.future:
            event.ignore()
        else:
            super().closeEvent(event)

    def shutdown(self):
        self.timer.stop()
        self.search_timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.db.close()


class RedUsersLab151(engine.RedUsersLab):
    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть DCM",
            "",
            "DCM (*.dcm *.dcM *.dCm *.dCM *.Dcm *.DcM *.DCm *.DCM)",
        )
        if paths:
            self.add_files(paths, True)

    def add_files(self, paths, select=False):
        return super().add_files(
            (p for p in paths if str(p).lower().endswith(".dcm")), select
        )

    def append_batch(self, paths, select, valid):
        # Paths from discover_dcm are already absolute and never cross symlinks.
        iterator = iter(paths)

        def chunk():
            nonlocal select
            if not valid() or not self.poll_timer.isActive():
                return
            first = None
            self.files.setUpdatesEnabled(False)
            try:
                for _ in range(150):
                    path = next(iterator, None)
                    if path is None:
                        break
                    key = os.path.normcase(path)
                    item = self.known_files.get(key)
                    if item is None:
                        item = QListWidgetItem(os.path.basename(path))
                        item.setData(Qt.ItemDataRole.UserRole, path)
                        item.setToolTip(path)
                        self.files.addItem(item)
                        self.known_files[key] = item
                    if first is None:
                        first = item
            finally:
                self.files.setUpdatesEnabled(True)
            if first is not None and (select or self.files.currentRow() < 0):
                select = False
                self.files.setCurrentItem(first)
            if path is not None:
                QTimer.singleShot(10, self, chunk)

        chunk()

    def open_folder(self):
        roots = choose_roots(
            self, getattr(self, "viewer_roots", []), "Открыть папки DCM", "Открыть"
        )
        if not roots:
            return
        self.viewer_roots = roots
        if hasattr(self, "folder_cancel"):
            self.folder_cancel.set()
        stop = self.folder_cancel = threading.Event()
        self.statusBar().showMessage("Поиск DCM во вложенных папках…")

        def found(result):
            if stop.is_set():
                return
            _, paths, skipped = result
            self.statusBar().showMessage(
                f"Найдено DCM: {len(paths)}. Пропущено: {skipped}."
            )
            self.append_batch(
                sorted(paths, key=str.casefold), True, lambda: not stop.is_set()
            )

        self.submit(
            discover_dcm,
            (roots, None, stop, False),
            found,
            lambda msg: None if stop.is_set() else self.error(msg),
            background=True,
        )

    def start_watch(self):
        roots = choose_roots(
            self, getattr(self, "last_watch", []), "Автоимпорт DCM", "Запустить"
        )
        if not roots:
            return
        self.stop_watch()
        self.last_watch = roots
        self.watch_dir = tuple(roots)
        self.watch_stop = threading.Event()
        self.watch_states.clear()
        self.watch_imported.clear()
        self.watch_busy = False
        self.watch_status.setText(f"Автоимпорт DCM · папок {len(roots)}")
        self.watch_status.setToolTip("\n".join(map(str, roots)))
        self.watch_status.setStyleSheet("color:#4ade80")
        self.check_folder()

    def stop_watch(self):
        if hasattr(self, "watch_stop"):
            self.watch_stop.set()
        self.watch_timer.stop()
        super().stop_watch()

    def check_folder(self):
        if not self.watch_dir or self.watch_busy:
            return
        self.watch_timer.stop()
        self.watch_busy = True
        stop = self.watch_stop

        def again(delay):
            if not stop.is_set():
                self.watch_busy = False
                self.watch_timer.start(delay)

        def found(result):
            if stop.is_set():
                return
            _, paths, skipped = result
            stable = {p: s for p, s in paths.items() if self.watch_states.get(p) == s}
            added = [p for p, s in stable.items() if self.watch_imported.get(p) != s]
            self.watch_states = paths
            self.watch_imported = stable
            if added:
                self.append_batch(added, False, lambda: not stop.is_set())
            if skipped:
                self.statusBar().showMessage(f"Автоимпорт DCM · пропущено {skipped}")
            again(3000 if len(stable) < len(paths) or len(paths) < 1000 else 30000)

        def failed(message):
            if not stop.is_set():
                self.statusBar().showMessage("Автоимпорт DCM · " + message)
                again(30000)

        self.submit(
            discover_dcm,
            (self.watch_dir, None, stop, False),
            found,
            failed,
            background=True,
        )

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            for name in ("watch_stop", "folder_cancel"):
                if hasattr(self, name):
                    getattr(self, name).set()

    def __init__(self):
        super().__init__()
        self.archive_db = self.data_dir.parent / "Archive" / "RedUsersLab.sqlite3"
        initialize_database(self.archive_db)
        button = self.button("АРХИВ РК", self.open_archive)
        button.setStyleSheet("background:#9f2525;color:white;font-weight:bold")
        self.centralWidget().layout().itemAt(1).layout().insertWidget(0, button)
        layout = self.scroll_tab("Архив")
        for text, fn, key in [
            ("Открыть архив РК", self.open_archive, "Ctrl+J"),
            ("Получить данные из журнала", self.transfer_journal_card, "Ctrl+Shift+J"),
            ("Показать связь с Excel", self.show_current_link, None),
            ("Резервная копия базы", self.backup_archive, None),
            ("Открыть каталог данных", self.open_data_directory, None),
            ("Показать / скрыть размеры", self.toggle_measurement_labels, "Ctrl+M"),
        ]:
            layout.addWidget(self.button(text + ("  ·  " + key if key else ""), fn))
            if key:
                shortcut = QShortcut(QKeySequence(key), self)
                shortcut.activated.connect(fn)
                self.shortcuts.append(shortcut)
        self.archive_summary = self.label()
        layout.addWidget(self.archive_summary)
        layout.addWidget(
            self.label(
                "Совпадение номера требует проверки специалистом. Знаки < и > взяты из журнала. Автоматическая оценка не выполняется."
            )
        )
        layout.addStretch()
        self.update_archive_summary()

    def update_archive_summary(self):
        with closing(database_connect(self.archive_db)) as db:
            self.archive_summary.setText(stats(db))

    def open_archive(self):
        if not self.save_record():
            return
        dlg = ArchiveDialog(self, self.archive_db)
        try:
            dlg.exec()
            path = dlg.requested_open
        finally:
            dlg.shutdown()
            dlg.deleteLater()
        self.update_archive_summary()
        if path:
            self.add_files([path], True)

    def get_current_journal_link(self):
        if self.record is None or self.raw is None:
            raise ValueError("Откройте DCM и дождитесь загрузки кадра.")
        engine.verify_source(self.path, self.stamp)
        with closing(database_connect(self.archive_db)) as db:
            row = db.execute(
                """SELECT j.*,l.path AS linked_path,l.confirmed AS confirmed_at FROM journal j
    JOIN links l ON l.journal_id=j.id WHERE l.path=? AND l.size=? AND l.mtime=?""",
                (normalized_path(self.path), *self.stamp),
            ).fetchone()
            if not row:
                raise ValueError("Нет связи. Проверьте соответствие в архиве (Ctrl+J).")
            return dict(row)

    def show_current_link(self):
        try:
            r = self.get_current_journal_link()
            box = QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(
                f"""Заключение {r['report']} от {r['control_date']}
Линия {r['line']}    Стык {r['joint']}
Размер {r['dimension']}    Категория {r['category']}
Клеймо {r['welder']}    Результат {r['result']}
U: {r['defects']}
{('Подтверждено ' + r['confirmed_at']) if r['confirmed_at'] else 'Автосвязь по номеру. Сверьте маркировку.'}"""
            )
            box.exec()
        except Exception as exc:
            self.error(exc)

    def transfer_journal_card(self):
        try:
            r = self.get_current_journal_link()
            if not self.save_record():
                return
            v = r["exposures"]
            if v.isdecimal() and int(v) != len(self.frames):
                if not ask(
                    self,
                    f"В столбце V указано {v}, в DCM экспозиций: {len(self.frames)}. Проверьте соответствие. Продолжить?",
                ):
                    return
            fields = {
                k: self.card_fields[k]
                for k in "joint line drawing material welder category diameter thickness report date contractor".split()
            }
            additions = {}
            conflicts = []
            for key in [*fields, "journal_u"]:
                val = r[{"date": "control_date", "journal_u": "defects"}.get(key, key)]
                current = (
                    fields[key].text()
                    if key in fields
                    else self.journal_u.toPlainText()
                ).strip()
                if not val:
                    continue
                if not current:
                    additions[key] = val
                elif current != val:
                    conflicts.append(key)
            if not ask(
                self,
                f"""Заключение {r['report']}    Линия {r['line']}    Стык {r['joint']}
{"" if r["confirmed_at"] else "Автосвязь. Сверьте стык и линию на снимке."}
Заполнить пустые поля ({len(additions)})?
Сохранить прежние значения при расхождениях: {', '.join(conflicts) or 'расхождений нет'}.
Решение специалиста не изменится.""",
            ):
                return
            if self.get_current_journal_link() != r:
                raise ValueError("Связь изменилась. Повторите перенос.")
            for key, val in additions.items():
                if key == "journal_u":
                    self.journal_u.setPlainText(val)
                else:
                    fields[key].setText(val)
            self.record["journal_import"] = dict(
                journal_id=r["id"],
                row_number=r["row_number"],
                link_method="manual" if r["confirmed_at"] else "auto",
                source_report=r["report"],
                source_result=r["result"],
                source_u=r["defects"],
                source_values=json.loads(r["original_row"]),
                imported_at=time_now(),
                conflicts=conflicts,
            )
            if self.save_record():
                self.tabs.setCurrentIndex(2)
                self.info_message(
                    f"Заполнено полей: {len(additions)}. Результат журнала: {r['result']}"
                )
        except Exception as exc:
            self.error(exc)

    def backup_archive(self):
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Новая копия базы",
            str(Path.home() / datetime.now().strftime("Archive_%Y%m%d_%H%M%S.sqlite3")),
            "SQLite (*.sqlite3)",
        )
        if not target:
            return
        try:
            path = Path(target)
            if path.suffix.lower() != ".sqlite3":
                raise ValueError("Требуется расширение .sqlite3")
            path.touch(exist_ok=False)
            try:
                with (
                    closing(database_connect(self.archive_db)) as source,
                    closing(sqlite3.connect(path)) as dest,
                ):
                    source.backup(dest)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self.info_message(
                "Копия базы создана. Снимки, карточки и разметка хранятся отдельно."
            )
        except Exception as exc:
            self.error(exc)

    def open_data_directory(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.data_dir.parent))):
            self.error("Не удалось открыть каталог данных.")

    def update_measurements(self):
        self.view.measurement_scale = self.scale.value()
        self.view.update()
        super().update_measurements()

    def toggle_measurement_labels(self):
        self.view.show_measurements = not self.view.show_measurements
        self.view.update()

    def norm_from_card(self):
        self.norm_group.setCurrentIndex(0)
        try:
            thickness = float(self.card_fields["thickness"].text().replace(",", "."))
            if not 0 < thickness <= 1000:
                raise ValueError()
        except ValueError:
            self.info_message("Укажите толщину стенки.")
            return
        self.norm_thickness.setValue(thickness)
        category = (
            re.sub(r"[\s.\-_/]+", "", self.card_fields["category"].text().upper())
            .replace("А", "A")
            .replace("В", "B")
        )
        # Only the base category is used to select the volume-defect table.
        category = re.sub(r"\([AБB]\)$", "", category)
        groups = {
            "IA": 1,
            "IБ": 1,
            "IB": 1,
            "IIA": 1,
            "IIБ": 1,
            "IIB": 1,
            "IIIБ": 1,
            "IIIB": 2,
            "IVБ": 3,
            "IVB": 3,
            "VB": 3,
        }
        self.norm_group.setCurrentIndex(groups.get(category, 0))
        self.show_norm()
        if category in groups:
            self.norm_output.setText(
                self.norm_output.text()
                + "\n\nТаблица 12.2 · Только объёмные дефекты. Для других типов проверьте отдельные требования и примечания. Подгруппа сохранена в карточке."
            )
        if category not in groups:
            self.info_message("Проверьте категорию и выберите группу вручную.")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("DefectVision")
    app.setOrganizationName("DefectVisionNDT")
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet(engine.STYLE + "QProgressBar::chunk{background:#b52b2b}")
    sys.excepthook = engine.exception_hook
    window = RedUsersLab151()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
