import sys
import os
import re
import json
import math
import sqlite3
import hashlib
import threading
import queue
import traceback
import shutil

from pathlib import Path
from datetime import datetime, date
from concurrent.futures import ThreadPoolExecutor

from openpyxl import load_workbook, Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill

from PySide6.QtCore import (
    Qt, QTimer, QPointF, QRectF
)

from PySide6.QtGui import (
    QColor, QPainter, QPen, QShortcut,
    QKeySequence, QFont
)

from PySide6.QtWidgets import (
    QApplication, QDialog, QWidget,
    QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit,
    QComboBox, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QHeaderView,
    QFileDialog, QMessageBox, QProgressBar,
    QInputDialog, QPlainTextEdit, QGroupBox,
    QFormLayout
)

import DefectVision as engine


VERSION = "1.5.1"
APP_NAME = "RedUsersLab"

engine.VERSION = VERSION

PAGE_SIZE = 200


def time_now():
    return datetime.now().isoformat(timespec="seconds")


def clean_text(value):
    if value is None:
        return ""

    if isinstance(value, datetime):
        return value.strftime("%d.%m.%Y")

    if isinstance(value, date):
        return value.strftime("%d.%m.%Y")

    if isinstance(value, float):
        if not math.isfinite(value):
            return ""

        if value.is_integer():
            return str(int(value))

        return str(value).replace(".", ",")

    return str(value).strip()


def normalize_text(value):
    return clean_text(value).upper().replace("Ё", "Е")


def report_key(value):
    text = normalize_text(value)

    translation = str.maketrans({
        "Т": "T",
        "П": "P",
        "И": "I",
        "Р": "P",
        "К": "K",
        "–": "-",
        "—": "-"
    })

    text = text.translate(translation)
    text = re.sub(r"\s+", "", text)

    match = re.fullmatch(
        r"TPI[-_]?PK[-_]?(\d+)",
        text
    )

    if not match:
        return ""

    return "TPI-PK-" + match.group(1)


def defect_summary(text):
    text = clean_text(text)

    return {
        "dno": int(text.upper() == "ДНО"),
        "accepted_marks": text.count("<"),
        "rejected_marks": text.count(">"),
        "intervals": len(
            re.findall(
                r"\(\s*\d+\s*[-–—]\s*\d+\s*\)",
                text
            )
        )
    }


def file_signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def normalized_path(path):
    return os.path.normcase(
        str(Path(path).resolve())
    )


def database_connect(path):
    connection = sqlite3.connect(
        str(path),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")

    return connection


def initialize_database(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    db = database_connect(path)

    try:
        db.execute("PRAGMA journal_mode=WAL")

        db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (
            name TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            report_key TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime INTEGER NOT NULL,
            search_text TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_file_key
        ON files(report_key);

        CREATE TABLE IF NOT EXISTS journal (
            id TEXT PRIMARY KEY,
            row_number INTEGER NOT NULL,
            report TEXT NOT NULL,
            report_key TEXT NOT NULL,
            control_date TEXT NOT NULL,
            contractor TEXT NOT NULL,
            drawing TEXT NOT NULL,
            line TEXT NOT NULL,
            joint TEXT NOT NULL,
            material TEXT NOT NULL,
            welder TEXT NOT NULL,
            category TEXT NOT NULL,
            dimension TEXT NOT NULL,
            diameter TEXT NOT NULL,
            thickness TEXT NOT NULL,
            result TEXT NOT NULL,
            result_key TEXT NOT NULL,
            status TEXT NOT NULL,
            defects TEXT NOT NULL,
            exposures TEXT NOT NULL,
            notes TEXT NOT NULL,
            dno INTEGER NOT NULL,
            accepted_marks INTEGER NOT NULL,
            rejected_marks INTEGER NOT NULL,
            intervals INTEGER NOT NULL,
            search_text TEXT NOT NULL,
            original_row TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_journal_key
        ON journal(report_key);

        CREATE INDEX IF NOT EXISTS idx_journal_result
        ON journal(result_key);

        CREATE TABLE IF NOT EXISTS links (
            journal_id TEXT PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            size INTEGER NOT NULL,
            mtime INTEGER NOT NULL,
            confirmed TEXT NOT NULL
        );
        """)

        db.commit()

    finally:
        db.close()


def save_setting(db, key, value):
    db.execute(
        "INSERT OR REPLACE INTO settings(name,value) "
        "VALUES(?,?)",
        (key, str(value))
    )


def read_setting(db, key, default=""):
    row = db.execute(
        "SELECT value FROM settings WHERE name=?",
        (key,)
    ).fetchone()

    return row["value"] if row else default


class OperationCancelled(Exception):
    pass


def scan_archive(db_path, folder, progress, cancel):
    folder = Path(folder).resolve()

    if not folder.is_dir():
        raise ValueError("Папка архива недоступна")

    records = []
    errors = []

    for path in folder.iterdir():
        if cancel.is_set():
            raise OperationCancelled()

        if path.suffix.lower() not in engine.DCM_FORMATS:
            continue

        try:
            if not path.is_file():
                continue

            size, stamp = file_signature(path)

            if size <= 0:
                errors.append(path.name)
                continue

            records.append((
                normalized_path(path),
                path.name,
                report_key(path.stem),
                size,
                stamp,
                normalize_text(path.name)
            ))

            if len(records) % 100 == 0:
                progress(
                    len(records),
                    0,
                    f"Обнаружено DCM: {len(records)}"
                )

        except OSError:
            errors.append(path.name)

    if not records:
        raise ValueError(
            "В выбранной папке нет доступных DCM. "
            "Предыдущий индекс сохранён."
        )

    db = database_connect(db_path)

    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM files")

        query = """
        INSERT INTO files(
            path,name,report_key,size,mtime,search_text
        ) VALUES(?,?,?,?,?,?)
        """

        for start in range(0, len(records), 500):
            if cancel.is_set():
                raise OperationCancelled()

            db.executemany(
                query, records[start:start + 500]
            )

            progress(
                min(start + 500, len(records)),
                len(records),
                "Сохранение индекса DCM"
            )

        save_setting(db, "archive_folder", folder)
        save_setting(db, "archive_updated", time_now())

        db.execute("""
        DELETE FROM links
        WHERE NOT EXISTS (
            SELECT 1 FROM files f
            WHERE f.path=links.path
              AND f.size=links.size
              AND f.mtime=links.mtime
        )
        """)

        if cancel.is_set():
            raise OperationCancelled()

        db.commit()

        return (
            f"Индексировано DCM: {len(records)}\n"
            f"Пропущено или недоступно: {len(errors)}\n\n"
            "Снимки не изменены и не загружены "
            "целиком в оперативную память.\n"
            "Пиксельные данные проверяются при открытии."
        )

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def workbook_sheets(path):
    workbook = load_workbook(
        str(path),
        read_only=True,
        data_only=True,
        keep_links=False
    )

    try:
        return list(workbook.sheetnames)

    finally:
        workbook.close()


def convert_excel_row(values, number, source, sheet):
    cells = [clean_text(value) for value in values]

    while len(cells) < 26:
        cells.append("")

    cells = cells[:26]

    report = cells[18]
    line = cells[5]
    joint = cells[9]
    result = cells[17]
    defects = cells[20]

    header = normalize_text(report)

    if (
        "ЗАКЛЮЧЕН" in header
        or "НОМЕР" in header
    ):
        return None

    if not report and not (line and joint):
        return None

    if not report and not result and not defects:
        return None

    if (
        normalize_text(line) in ("№ ЛИНИИ", "ЛИНИЯ")
        or normalize_text(joint) in ("№ СТЫКА", "СТЫК")
    ):
        return None

    summary = defect_summary(defects)

    original = json.dumps(
        cells, ensure_ascii=False
    )

    identity = (
        normalized_path(source)
        + "|" + sheet
        + "|" + str(number)
        + "|" + original
    )

    row_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    return (
        row_id,
        number,
        report,
        report_key(report),
        cells[2],
        cells[1],
        cells[3],
        line,
        joint,
        cells[6],
        cells[7],
        cells[8],
        cells[10],
        cells[13] or cells[11],
        cells[14],
        result,
        normalize_text(result),
        cells[19],
        defects,
        cells[21],
        cells[22],
        summary["dno"],
        summary["accepted_marks"],
        summary["rejected_marks"],
        summary["intervals"],
        normalize_text(" | ".join(cells)),
        original
    )


def import_excel(db_path, path, sheet, progress, cancel):
    path = Path(path).resolve()

    if path.suffix.lower() != ".xlsx":
        raise ValueError(
            "В этой версии импортируется XLSX."
        )

    initial_stamp = file_signature(path)

    workbook = load_workbook(
        str(path),
        read_only=True,
        data_only=True,
        keep_links=False
    )

    db = database_connect(db_path)

    try:
        if sheet not in workbook.sheetnames:
            raise ValueError("Лист не найден")

        ws = workbook[sheet]
        total = ws.max_row or 0

        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM journal")

        query = """
        INSERT INTO journal(
            id,row_number,report,report_key,
            control_date,contractor,drawing,
            line,joint,material,welder,category,
            dimension,diameter,thickness,
            result,result_key,status,defects,
            exposures,notes,dno,accepted_marks,
            rejected_marks,intervals,
            search_text,original_row
        ) VALUES(
            ?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?
        )
        """

        buffer = []
        imported = 0
        recognized = 0
        skipped = 0

        for number, values in enumerate(
            ws.iter_rows(
                min_row=1,
                max_col=26,
                values_only=True
            ),
            start=1
        ):
            if cancel.is_set():
                raise OperationCancelled()

            row = convert_excel_row(
                values, number, path, sheet
            )

            if row is None:
                skipped += 1
            else:
                buffer.append(row)
                imported += 1

                if row[3]:
                    recognized += 1

            if len(buffer) >= 300:
                db.executemany(query, buffer)
                buffer.clear()

            if number % 100 == 0:
                progress(
                    number,
                    total,
                    f"Обработано строк: {number}; "
                    f"импортировано: {imported}"
                )

        if buffer:
            db.executemany(query, buffer)

        if imported == 0:
            raise ValueError(
                "Не найдено строк журнала. "
                "Проверьте выбранный лист и расположение A–Z."
            )

        if recognized == 0:
            raise ValueError(
                "В столбце S не найдено ни одного номера "
                "формата TPI-РК-.... "
                "Предыдущий журнал сохранён."
            )

        if file_signature(path) != initial_stamp:
            raise ValueError(
                "Excel изменился во время импорта. "
                "Повторите импорт после сохранения книги."
            )

        if cancel.is_set():
            raise OperationCancelled()

        db.execute("""
        DELETE FROM links
        WHERE journal_id NOT IN (
            SELECT id FROM journal
        )
        """)

        save_setting(db, "excel_path", path)
        save_setting(db, "excel_sheet", sheet)
        save_setting(db, "excel_updated", time_now())

        db.commit()

        return (
            f"Импортировано строк: {imported}\n"
            f"Распознано номеров заключений: {recognized}\n"
            f"Пропущено пустых и служебных строк: {skipped}\n"
            f"Лист: {sheet}\n\n"
            "Исходный Excel не изменён.\n"
            "Значения формул читаются из сохранённого "
            "Excel результата вычислений."
        )

    except Exception:
        db.rollback()
        raise

    finally:
        workbook.close()
        db.close()


def write_excel_export(rows, target):
    target = Path(target)

    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Архив РК")

    headers = [
        "№",
        "Подрядчик",
        "Дата контроля",
        "№ чертежа",
        "Сцепка",
        "№ линии",
        "Материал",
        "Клеймо",
        "Категория",
        "№ стыка",
        "Типоразмер",
        "L",
        "M",
        "N",
        "O",
        "Тип соединения",
        "Способ сварки",
        "Результат",
        "№ заключения",
        "Статус",
        "Обнаруженные дефекты",
        "Количество",
        "Примечание",
        "Вид контроля",
        "Плёнка / цифра",
        "Реестр",
        "Подтверждённый DCM"
    ]

    header_cells = []

    for title in headers:
        cell = WriteOnlyCell(sheet, value=title)

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="8B2020"
        )

        header_cells.append(cell)

    sheet.append(header_cells)

    count = 0

    for row in rows:
        values = json.loads(row["original_row"])
        values.append(row["linked_path"] or "")

        result = []

        for value in values:
            cell = WriteOnlyCell(
                sheet, value=str(value)
            )

            # Текст Excel не должен исполняться как формула.
            cell.data_type = "s"
            result.append(cell)

        sheet.append(result)
        count += 1

    temporary = target.with_name(
        target.stem + ".temporary.xlsx"
    )

    try:
        workbook.save(temporary)
        os.replace(temporary, target)

    finally:
        if temporary.exists():
            temporary.unlink()

    return count


OriginalCanvas = engine.ImageCanvas


class MeasurementCanvas(OriginalCanvas):
    def __init__(self):
        super().__init__()
        self.measurement_scale = 0.0
        self.show_measurements = True

    def raw_to_canvas(self, x, y):
        x = (x - self.center_x) * self.zoom
        y = (y - self.center_y) * self.zoom

        if self.flip_h:
            x = -x

        if self.flip_v:
            y = -y

        angle = math.radians(self.rotation)

        rx = x * math.cos(angle) - y * math.sin(angle)
        ry = x * math.sin(angle) + y * math.cos(angle)

        return QPointF(
            self.width() / 2 + rx,
            self.height() / 2 + ry
        )

    def paintEvent(self, event):
        super().paintEvent(event)

        if (
            self.image is None
            or not self.show_measurements
            or not self.lines
        ):
            return

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing,
            True
        )

        font = QFont("Segoe UI", 9)
        font.setBold(True)

        painter.setFont(font)

        for number, line in enumerate(self.lines, start=1):
            x1, y1, x2, y2 = line

            p1 = self.raw_to_canvas(x1, y1)
            p2 = self.raw_to_canvas(x2, y2)

            px = math.hypot(x2 - x1, y2 - y1)

            if self.measurement_scale > 0:
                length = px * self.measurement_scale
                text = f"{number}: {length:.3f} мм"
            else:
                text = f"{number}: {px:.2f} px"

            text = text.replace(".", ",")

            painter.setPen(
                QPen(QColor("#45f4e4"), 1.5)
            )

            painter.setBrush(QColor("#45f4e4"))

            painter.drawEllipse(p1, 3.0, 3.0)
            painter.drawEllipse(p2, 3.0, 3.0)

            center_x = (p1.x() + p2.x()) / 2
            center_y = (p1.y() + p2.y()) / 2

            width = painter.fontMetrics().horizontalAdvance(
                text
            ) + 18

            rect = QRectF(
                center_x - width / 2,
                center_y - 31,
                width,
                23
            )

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(5, 16, 22, 220))

            painter.drawRoundedRect(rect, 5, 5)

            painter.setPen(QColor("#65fff0"))

            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                text
            )

        painter.end()


engine.ImageCanvas = MeasurementCanvas


class ArchiveDialog(QDialog):
    def __init__(self, parent, db_path):
        super().__init__(parent)

        self.owner = parent
        self.db_path = Path(db_path)

        initialize_database(self.db_path)

        self.db = database_connect(self.db_path)

        self.setWindowTitle(
            "RedUsersLab — Архив радиографического контроля"
        )

        self.resize(1450, 850)

        self.page = 0
        self.total = 0
        self.rows = []

        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None

        self.cancel_event = threading.Event()
        self.messages = queue.Queue()

        self.busy = False
        self.closed_database = False
        self.requested_open = None

        self.create_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll_task)
        self.timer.start(120)

        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.timeout.connect(
            self.reset_and_refresh
        )

        self.refresh_all()

    def button(self, text, function):
        button = QPushButton(text)

        button.clicked.connect(
            lambda checked=False: function()
        )

        return button

    def create_ui(self):
        layout = QVBoxLayout(self)

        title = QLabel(
            "АРХИВ РАДИОГРАФИЧЕСКОГО КОНТРОЛЯ"
        )

        title.setStyleSheet(
            "font-size:18px;font-weight:700;"
            "color:#f1f5f9;padding:8px;"
        )

        layout.addWidget(title)

        toolbar = QHBoxLayout()

        self.scan_button = self.button(
            "Сканировать DCM", self.choose_archive
        )

        self.excel_button = self.button(
            "Импорт XLSX", self.choose_excel
        )

        self.refresh_button = self.button(
            "Обновить список", self.refresh_all
        )

        self.export_button = self.button(
            "Экспорт XLSX", self.export_excel
        )

        self.cancel_button = self.button(
            "Остановить", self.cancel_task
        )

        self.cancel_button.setEnabled(False)

        for button in (
            self.scan_button,
            self.excel_button,
            self.refresh_button,
            self.export_button,
            self.cancel_button
        ):
            toolbar.addWidget(button)

        layout.addLayout(toolbar)

        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)

        self.stats_label.setStyleSheet(
            "background:#1d2732;"
            "font-size:14px;"
            "font-weight:600;"
            "padding:12px;"
            "border-radius:6px;"
        )

        layout.addWidget(self.stats_label)

        self.source_label = QLabel()
        self.source_label.setWordWrap(True)
        self.source_label.setTextFormat(Qt.TextFormat.PlainText)

        layout.addWidget(self.source_label)

        filters = QHBoxLayout()

        self.search = QLineEdit()

        self.search.setPlaceholderText(
            "Заключение, линия, стык, клеймо, "
            "дефект, дата, материал..."
        )

        self.search.textChanged.connect(
            lambda: self.search_timer.start(250)
        )

        filters.addWidget(self.search, 1)

        self.mode = QComboBox()

        self.mode.addItems([
            "Журнал Excel",
            "Все DCM",
            "DCM без подтверждения"
        ])

        self.mode.currentIndexChanged.connect(
            self.reset_and_refresh
        )

        filters.addWidget(self.mode)

        self.result_filter = QComboBox()

        self.result_filter.addItems([
            "Все результаты",
            "Годен",
            "Ремонт",
            "ДНО",
            "Есть знак >",
            "Есть знак <",
            "Есть подтверждённый DCM",
            "Без подтверждённого DCM",
            "Есть кандидат по номеру"
        ])

        self.result_filter.currentIndexChanged.connect(
            self.reset_and_refresh
        )

        filters.addWidget(self.result_filter)

        filters.addWidget(
            self.button("Сброс", self.reset_filters)
        )

        layout.addLayout(filters)

        self.table = QTableWidget()

        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )

        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(False)

        self.table.verticalHeader().setVisible(False)

        self.table.currentCellChanged.connect(
            self.show_details
        )

        self.table.cellDoubleClicked.connect(
            lambda row, column: self.open_selected()
        )

        self.table.setStyleSheet("""
        QTableWidget {
            background:#10151b;
            alternate-background-color:#171e27;
            gridline-color:#2e3846;
            selection-background-color:#6e2424;
            selection-color:white;
        }
        QHeaderView::section {
            background:#293442;
            color:#e5e7eb;
            padding:7px;
            border:1px solid #364252;
        }
        """)

        layout.addWidget(self.table, 1)

        navigation = QHBoxLayout()

        self.prev_button = self.button(
            "◀ Предыдущие", self.previous_page
        )

        self.next_button = self.button(
            "Следующие ▶", self.next_page
        )

        self.page_label = QLabel()

        navigation.addWidget(self.prev_button)
        navigation.addWidget(self.page_label)
        navigation.addWidget(self.next_button)
        navigation.addStretch()

        layout.addLayout(navigation)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(130)

        layout.addWidget(self.details)

        actions = QHBoxLayout()

        self.open_button = self.button(
            "Открыть DCM", self.open_selected
        )

        self.link_button = self.button(
            "Подтвердить соответствие",
            self.confirm_link
        )

        self.manual_button = self.button(
            "Связать вручную", self.manual_link
        )

        self.unlink_button = self.button(
            "Удалить связь", self.remove_link
        )

        self.copy_button = self.button(
            "Копировать U", self.copy_defects
        )

        for button in (
            self.open_button,
            self.link_button,
            self.manual_button,
            self.unlink_button,
            self.copy_button
        ):
            actions.addWidget(button)

        layout.addLayout(actions)

        self.progress = QProgressBar()
        self.progress.hide()

        layout.addWidget(self.progress)

        self.operation_label = QLabel(
            "Готово. Исходные документы не изменяются."
        )

        layout.addWidget(self.operation_label)

    def message(self, text):
        QMessageBox.information(
            self, APP_NAME, str(text)
        )

    def error(self, text):
        QMessageBox.critical(
            self, APP_NAME, str(text)
        )

    def choose_archive(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите общую папку с DCM",
            read_setting(self.db, "archive_folder")
        )

        if not folder:
            return

        existing = read_setting(self.db, "archive_folder")

        if existing and (
            normalized_path(existing) != normalized_path(folder)
        ):
            answer = QMessageBox.question(
                self,
                APP_NAME,
                "Заменить индекс предыдущей папки?\n"
                "Файлы на диске не удаляются."
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        self.start_task(
            scan_archive,
            (self.db_path, folder)
        )

    def choose_excel(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите журнал РК",
            read_setting(self.db, "excel_path"),
            "Excel (*.xlsx)"
        )

        if not path:
            return

        try:
            sheets = workbook_sheets(path)

            if not sheets:
                raise ValueError("В книге нет листов")

            if len(sheets) == 1:
                sheet = sheets[0]
            else:
                sheet, ok = QInputDialog.getItem(
                    self,
                    "Выбор листа",
                    "Лист журнала РК:",
                    sheets,
                    0,
                    False
                )

                if not ok:
                    return

            answer = QMessageBox.question(
                self,
                APP_NAME,
                f"Импортировать лист «{sheet}»?\n\n"
                "Используется схема столбцов A–Z.\n"
                "Текущий импортированный журнал будет заменён.\n"
                "Исходный Excel не изменяется.\n"
                "Изменённые строки потребуют повторного "
                "подтверждения связи с DCM."
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

            self.start_task(
                import_excel,
                (self.db_path, path, sheet)
            )

        except Exception as exc:
            self.error(exc)

    def start_task(self, function, arguments):
        if self.busy:
            return

        self.busy = True
        self.cancel_event.clear()

        self.progress.setRange(0, 0)
        self.progress.show()

        self.operation_label.setText("Выполнение операции...")

        self.set_controls_busy(True)

        def progress(value, maximum, message):
            self.messages.put(
                (value, maximum, message)
            )

        self.future = self.executor.submit(
            function,
            *arguments,
            progress,
            self.cancel_event
        )

    def set_controls_busy(self, busy):
        for button in (
            self.scan_button,
            self.excel_button,
            self.export_button,
            self.refresh_button,
            self.open_button,
            self.link_button,
            self.manual_button,
            self.unlink_button
        ):
            button.setEnabled(not busy)

        self.cancel_button.setEnabled(busy)

    def cancel_task(self):
        self.cancel_event.set()
        self.operation_label.setText("Остановка операции...")

    def poll_task(self):
        while True:
            try:
                value, maximum, message = (
                    self.messages.get_nowait()
                )
            except queue.Empty:
                break

            if maximum > 0:
                self.progress.setRange(0, maximum)
                self.progress.setValue(min(value, maximum))
            else:
                self.progress.setRange(0, 0)

            self.operation_label.setText(message)

        if self.future is None or not self.future.done():
            return

        future = self.future
        self.future = None
        self.busy = False

        self.progress.hide()
        self.set_controls_busy(False)

        try:
            result = future.result()

            self.operation_label.setText(
                "Операция завершена."
            )

            self.page = 0
            self.refresh_all()
            self.message(result)

        except OperationCancelled:
            self.operation_label.setText(
                "Операция отменена. "
                "Предыдущие данные сохранены."
            )

        except Exception as exc:
            self.operation_label.setText("Ошибка операции")
            self.error(exc)

    def refresh_statistics(self):
        files = self.db.execute(
            "SELECT COUNT(*) FROM files"
        ).fetchone()[0]

        row = self.db.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN result_key='ГОДЕН'
                    THEN 1 ELSE 0 END) AS good,
                SUM(CASE WHEN result_key='РЕМОНТ'
                    THEN 1 ELSE 0 END) AS repair,
                SUM(dno) AS dno,
                SUM(CASE WHEN rejected_marks>0
                    THEN 1 ELSE 0 END) AS rejected
            FROM journal
        """).fetchone()

        linked = self.db.execute(
            "SELECT COUNT(*) FROM links"
        ).fetchone()[0]

        self.stats_label.setText(
            f"DCM: {files}     |     "
            f"Строк журнала: {row['total']}     |     "
            f"Годен: {row['good'] or 0}     |     "
            f"Ремонт: {row['repair'] or 0}     |     "
            f"ДНО: {row['dno'] or 0}     |     "
            f"Строк со знаком >: {row['rejected'] or 0}     |     "
            f"Подтверждено связей: {linked}"
        )

        archive = read_setting(
            self.db, "archive_folder", "не выбран"
        )

        excel = read_setting(
            self.db, "excel_path", "не выбран"
        )

        self.source_label.setText(
            f"Архив: {archive}\n"
            f"Журнал: {excel}"
        )

    def refresh_all(self):
        self.refresh_statistics()
        self.refresh_table()

    def reset_filters(self):
        self.search.clear()
        self.result_filter.setCurrentIndex(0)
        self.mode.setCurrentIndex(0)

        self.reset_and_refresh()

    def reset_and_refresh(self, *args):
        self.page = 0
        self.refresh_table()

    def query_parts(self):
        text = normalize_text(self.search.text())

        conditions = []
        params = []

        if self.mode.currentIndex() == 0:
            source = """
                FROM journal j
                LEFT JOIN links l
                ON l.journal_id=j.id
            """

            fields = """
                j.*,
                l.path AS linked_path,
                l.size AS linked_size,
                l.mtime AS linked_mtime,
                (
                    SELECT COUNT(*)
                    FROM files f
                    WHERE f.report_key=j.report_key
                      AND j.report_key<>''
                ) AS candidate_count
            """

            if text:
                key = report_key(text)

                if key:
                    conditions.append(
                        "(instr(j.search_text,?)>0 "
                        "OR j.report_key=?)"
                    )

                    params.extend([text, key])

                else:
                    conditions.append(
                        "instr(j.search_text,?)>0"
                    )
                    params.append(text)

            filters = {
                1: "j.result_key='ГОДЕН'",
                2: "j.result_key='РЕМОНТ'",
                3: "j.dno=1",
                4: "j.rejected_marks>0",
                5: "j.accepted_marks>0",
                6: "l.path IS NOT NULL",
                7: "l.path IS NULL",
                8: (
                    "j.report_key<>'' AND EXISTS("
                    "SELECT 1 FROM files f "
                    "WHERE f.report_key=j.report_key)"
                )
            }

            selected = self.result_filter.currentIndex()

            if selected in filters:
                conditions.append(filters[selected])

            order = " ORDER BY j.row_number DESC"

        else:
            source = """
                FROM files f
                LEFT JOIN links l
                ON l.path=f.path
            """

            fields = """
                f.*,
                l.journal_id AS journal_id
            """

            if text:
                key = report_key(text)

                if key:
                    conditions.append(
                        "(instr(f.search_text,?)>0 "
                        "OR f.report_key=?)"
                    )
                    params.extend([text, key])

                else:
                    conditions.append(
                        "instr(f.search_text,?)>0"
                    )
                    params.append(text)

            if self.mode.currentIndex() == 2:
                conditions.append("l.path IS NULL")

            order = " ORDER BY f.name"

        where = ""

        if conditions:
            where = " WHERE " + " AND ".join(conditions)

        return fields, source + where, order, params

    def refresh_table(self):
        fields, source, order, params = self.query_parts()

        self.total = self.db.execute(
            "SELECT COUNT(*) " + source,
            params
        ).fetchone()[0]

        max_page = max(
            0, (self.total - 1) // PAGE_SIZE
        )

        self.page = min(self.page, max_page)

        query = (
            "SELECT " + fields + source + order
            + " LIMIT ? OFFSET ?"
        )

        self.rows = self.db.execute(
            query,
            params + [
                PAGE_SIZE,
                self.page * PAGE_SIZE
            ]
        ).fetchall()

        journal_mode = self.mode.currentIndex() == 0

        self.result_filter.setEnabled(journal_mode)

        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)

        self.table.clear()

        if journal_mode:
            headers = [
                "Строка",
                "Заключение",
                "Дата",
                "Линия",
                "Стык",
                "Размер",
                "Клеймо",
                "Категория",
                "Результат",
                "DCM",
                "Обнаруженные дефекты"
            ]

            widths = [
                65, 155, 100, 150, 80,
                120, 90, 90, 110, 145, 400
            ]

        else:
            headers = [
                "Имя DCM",
                "Размер, МиБ",
                "Связь с журналом",
                "Путь"
            ]

            widths = [260, 120, 190, 650]

        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(self.rows))

        for i, row in enumerate(self.rows):
            if journal_mode:
                if row["linked_path"]:
                    link_status = "Подтверждён"
                elif row["candidate_count"] == 1:
                    link_status = "Кандидат"
                elif row["candidate_count"] > 1:
                    link_status = "Несколько"
                else:
                    link_status = "Нет"

                values = [
                    row["row_number"],
                    row["report"],
                    row["control_date"],
                    row["line"],
                    row["joint"],
                    row["dimension"],
                    row["welder"],
                    row["category"],
                    row["result"],
                    link_status,
                    row["defects"]
                ]

            else:
                values = [
                    row["name"],
                    f"{row['size'] / 1048576:.2f}",
                    (
                        "Подтверждено"
                        if row["journal_id"] else "Нет"
                    ),
                    row["path"]
                ]

            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))

                if journal_mode:
                    if column == 8:
                        if row["result_key"] == "РЕМОНТ":
                            item.setForeground(
                                QColor("#ff6b6b")
                            )
                        elif row["result_key"] == "ГОДЕН":
                            item.setForeground(
                                QColor("#4ade80")
                            )

                    if column == 9:
                        if row["linked_path"]:
                            item.setForeground(
                                QColor("#4ade80")
                            )
                        elif row["candidate_count"] > 0:
                            item.setForeground(
                                QColor("#fbbf24")
                            )

                    if column == 10 and row["rejected_marks"]:
                        item.setForeground(
                            QColor("#ff7777")
                        )

                self.table.setItem(i, column, item)

        for column, width in enumerate(widths):
            self.table.setColumnWidth(column, width)

        self.table.horizontalHeader().setStretchLastSection(
            True
        )

        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(False)

        self.page_label.setText(
            f"Страница {self.page + 1} / {max_page + 1}   "
            f"Найдено: {self.total}"
        )

        self.prev_button.setEnabled(self.page > 0)
        self.next_button.setEnabled(self.page < max_page)

        self.details.clear()

        if self.rows:
            self.table.setCurrentCell(0, 0)
            self.show_details()

        if not self.busy:
            self.link_button.setEnabled(journal_mode)
            self.manual_button.setEnabled(journal_mode)
            self.unlink_button.setEnabled(journal_mode)
            self.copy_button.setEnabled(journal_mode)
            self.export_button.setEnabled(journal_mode)

    def selected_row(self):
        index = self.table.currentRow()

        if 0 <= index < len(self.rows):
            return self.rows[index]

        return None

    def show_details(self, *args):
        row = self.selected_row()

        if row is None:
            return

        if self.mode.currentIndex() != 0:
            self.details.setPlainText(
                f"Файл: {row['name']}\n"
                f"Путь: {row['path']}\n"
                f"Размер: {row['size']} байт\n"
                "Индексирование не заменяет проверку Pixel Data."
            )
            return

        self.details.setPlainText(
            f"Заключение: {row['report']}   "
            f"Линия: {row['line']}   "
            f"Стык: {row['joint']}\n"
            f"Чертёж: {row['drawing']}   "
            f"Материал: {row['material']}\n"
            f"Столбец U: {row['defects']}\n"
            f"Интервалов: {row['intervals']}   "
            f"Знаков <: {row['accepted_marks']}   "
            f"Знаков >: {row['rejected_marks']}\n"
            f"DCM: {row['linked_path'] or 'Не подтверждён'}"
        )

    def previous_page(self):
        if self.page > 0:
            self.page -= 1
            self.refresh_table()

    def next_page(self):
        if (self.page + 1) * PAGE_SIZE < self.total:
            self.page += 1
            self.refresh_table()

    def candidates(self, row):
        if not row["report_key"]:
            return []

        return self.db.execute("""
            SELECT * FROM files
            WHERE report_key=?
            ORDER BY name
        """, (row["report_key"],)).fetchall()

    def confirm_link(self):
        if self.busy or self.mode.currentIndex() != 0:
            return

        row = self.selected_row()

        if row is None:
            return

        candidates = self.candidates(row)

        if not candidates:
            self.message(
                "Совпадение по номеру не найдено. "
                "Используйте ручное сопоставление."
            )
            return

        if len(candidates) == 1:
            candidate = candidates[0]

        else:
            paths = [r["path"] for r in candidates]

            selected, ok = QInputDialog.getItem(
                self,
                APP_NAME,
                "Найдено несколько DCM. Выберите файл:",
                paths,
                0,
                False
            )

            if not ok:
                return

            candidate = next(
                r for r in candidates
                if r["path"] == selected
            )

        self.save_link(row, candidate)

    def manual_link(self):
        if self.busy or self.mode.currentIndex() != 0:
            return

        row = self.selected_row()

        if row is None:
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите DCM для выбранной строки",
            read_setting(self.db, "archive_folder"),
            "DCM (*.dcm *.dicom *.diconde)"
        )

        if not path:
            return

        candidate = self.db.execute(
            "SELECT * FROM files WHERE path=?",
            (normalized_path(path),)
        ).fetchone()

        if not candidate:
            self.message(
                "Файл не находится в текущем индексе. "
                "Сначала просканируйте папку архива."
            )
            return

        self.save_link(row, candidate)

    def save_link(self, row, candidate):
        try:
            engine.verify_source(
                candidate["path"],
                (candidate["size"], candidate["mtime"])
            )

            existing = self.db.execute(
                "SELECT journal_id FROM links WHERE path=?",
                (candidate["path"],)
            ).fetchone()

            if existing and existing["journal_id"] != row["id"]:
                raise ValueError(
                    "Этот DCM уже связан с другой строкой. "
                    "Сначала проверьте существующую связь."
                )

            answer = QMessageBox.question(
                self,
                "Подтверждение соответствия",
                f"Заключение: {row['report']}\n"
                f"Линия: {row['line']}\n"
                f"Стык: {row['joint']}\n"
                f"Дата: {row['control_date']}\n\n"
                f"Файл: {candidate['name']}\n\n"
                "Подтверждаете, что это один и тот же стык?\n"
                "Совпадение номера само по себе "
                "не подтверждает идентичность."
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

            with self.db:
                self.db.execute(
                    "DELETE FROM links WHERE journal_id=?",
                    (row["id"],)
                )

                self.db.execute("""
                    INSERT INTO links(
                        journal_id,path,size,mtime,confirmed
                    ) VALUES(?,?,?,?,?)
                """, (
                    row["id"],
                    candidate["path"],
                    candidate["size"],
                    candidate["mtime"],
                    time_now()
                ))

            self.refresh_all()

        except Exception as exc:
            self.error(exc)

    def remove_link(self):
        if self.busy or self.mode.currentIndex() != 0:
            return

        row = self.selected_row()

        if row is None or not row["linked_path"]:
            return

        answer = QMessageBox.question(
            self,
            APP_NAME,
            "Удалить только связь между DCM и журналом?\n"
            "Снимок и журнал не удаляются."
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        with self.db:
            self.db.execute(
                "DELETE FROM links WHERE journal_id=?",
                (row["id"],)
            )

        self.refresh_all()

    def open_selected(self):
        if self.busy:
            return

        row = self.selected_row()

        if row is None:
            return

        try:
            if self.mode.currentIndex() != 0:
                path = row["path"]
                stamp = (row["size"], row["mtime"])

            elif row["linked_path"]:
                path = row["linked_path"]
                stamp = (
                    row["linked_size"],
                    row["linked_mtime"]
                )

            else:
                candidates = self.candidates(row)

                if not candidates:
                    self.message(
                        "Файл по номеру не найден."
                    )
                    return

                if len(candidates) > 1:
                    self.message(
                        "Найдено несколько файлов. "
                        "Сначала подтвердите соответствие."
                    )
                    return

                candidate = candidates[0]

                answer = QMessageBox.question(
                    self,
                    APP_NAME,
                    f"Открыть кандидата для проверки?\n"
                    f"{candidate['name']}\n\n"
                    "Связь с журналом пока не подтверждена. "
                    "Данные в карточку не переносятся."
                )

                if answer != QMessageBox.StandardButton.Yes:
                    return

                path = candidate["path"]
                stamp = (
                    candidate["size"],
                    candidate["mtime"]
                )

            engine.verify_source(path, stamp)

            self.requested_open = path
            self.accept()

        except Exception as exc:
            self.error(exc)

    def copy_defects(self):
        if self.mode.currentIndex() != 0:
            return

        row = self.selected_row()

        if row:
            QApplication.clipboard().setText(
                row["defects"]
            )

            self.operation_label.setText(
                "Исходная запись U скопирована."
            )

    def export_excel(self):
        if self.busy or self.mode.currentIndex() != 0:
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт результатов поиска",
            str(
                Path.home()
                / "RedUsersLab_Archive_Export.xlsx"
            ),
            "Excel (*.xlsx)"
        )

        if not target:
            return

        try:
            target = Path(target).resolve()

            if target.suffix.lower() != ".xlsx":
                raise ValueError("Требуется расширение .xlsx")

            original = read_setting(
                self.db, "excel_path"
            )

            if original and (
                normalized_path(target)
                == normalized_path(original)
            ):
                raise ValueError(
                    "Запрещено перезаписывать рабочий журнал."
                )

            fields, source, order, params = self.query_parts()

            sql = "SELECT " + fields + source + order

            def worker(progress, cancel):
                connection = database_connect(self.db_path)

                try:
                    results = connection.execute(sql, params)

                    def iterator():
                        for index, record in enumerate(
                            results, start=1
                        ):
                            if cancel.is_set():
                                raise OperationCancelled()

                            if index % 200 == 0:
                                progress(
                                    index,
                                    0,
                                    f"Экспорт строк: {index}"
                                )

                            yield record

                    count = write_excel_export(
                        iterator(), target
                    )

                    return (
                        f"Экспортировано строк: {count}\n"
                        f"Файл: {target}\n\n"
                        "Создана отдельная книга. "
                        "Исходные формулы и макросы "
                        "в неё не копируются."
                    )

                finally:
                    connection.close()

            self.start_task(worker, ())

        except Exception as exc:
            self.error(exc)

    def shutdown(self):
        if self.closed_database:
            return

        self.timer.stop()
        self.search_timer.stop()

        self.executor.shutdown(
            wait=False,
            cancel_futures=True
        )

        self.db.close()
        self.closed_database = True

    def reject(self):
        if self.busy:
            self.message(
                "Сначала остановите текущую операцию "
                "или дождитесь её завершения."
            )
            return

        super().reject()

    def closeEvent(self, event):
        if self.busy:
            event.ignore()
            self.message(
                "Остановите текущую операцию."
            )
            return

        event.accept()


class RedUsersLab151(engine.RedUsersLab):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            f"RedUsersLab {VERSION} — "
            "Industrial Digital Radiography"
        )

        self.archive_dir = (
            self.data_dir.parent / "Archive"
        )

        self.archive_dir.mkdir(
            parents=True, exist_ok=True
        )

        self.archive_db = (
            self.archive_dir / "RedUsersLab.sqlite3"
        )

        initialize_database(self.archive_db)

        self.install_archive_controls()
        self.install_extra_shortcuts()

    def install_archive_controls(self):
        main = self.centralWidget().layout()

        toolbar_item = main.itemAt(1)

        if toolbar_item is not None:
            toolbar = toolbar_item.layout()

            if toolbar is not None:
                archive_button = self.button(
                    "АРХИВ РК",
                    self.open_archive
                )

                archive_button.setStyleSheet(
                    "background:#9f2525;"
                    "color:white;font-weight:700;"
                    "padding:7px;border-radius:5px;"
                )

                toolbar.insertWidget(0, archive_button)

        layout = self.scroll_tab("Архив")

        title = QLabel("RedUsersLab Archive")

        title.setStyleSheet(
            "font-size:17px;"
            "font-weight:700;"
            "color:#ef4444;"
        )

        layout.addWidget(title)

        layout.addWidget(
            self.button(
                "Открыть архив РК",
                self.open_archive
            )
        )

        layout.addWidget(
            self.button(
                "Получить данные из журнала",
                self.transfer_journal_card
            )
        )

        layout.addWidget(
            self.button(
                "Показать связь с Excel",
                self.show_current_link
            )
        )

        layout.addWidget(
            self.button(
                "Резервная копия базы",
                self.backup_archive
            )
        )

        layout.addWidget(
            self.button(
                "Открыть каталог данных",
                self.open_data_directory
            )
        )

        layout.addWidget(
            self.button(
                "Показать / скрыть размеры",
                self.toggle_measurement_labels
            )
        )

        self.archive_summary = self.label()
        layout.addWidget(self.archive_summary)

        layout.addWidget(self.label(
            "Ctrl+J — архив РК\n"
            "Ctrl+Shift+J — перенос подтверждённых "
            "данных журнала в карточку.\n\n"
            "Журнал импортируется только на чтение.\n"
            "Исходные DCM не изменяются.\n"
            "Автоматическое совпадение номера "
            "считается кандидатом до подтверждения."
        ))

        layout.addWidget(self.label(
            "Наличие знака < или > определяется "
            "по исходной записи специалиста. "
            "Программа не выполняет автоматическую "
            "нормативную оценку."
        ))

        layout.addStretch()

        self.update_archive_summary()

    def install_extra_shortcuts(self):
        actions = {
            "Ctrl+J": self.open_archive,
            "Ctrl+Shift+J": self.transfer_journal_card,
            "Ctrl+M": self.toggle_measurement_labels
        }

        for key, function in actions.items():
            shortcut = QShortcut(
                QKeySequence(key), self
            )

            shortcut.activated.connect(function)
            self.shortcuts.append(shortcut)

    def update_archive_summary(self):
        db = database_connect(self.archive_db)

        try:
            files = db.execute(
                "SELECT COUNT(*) FROM files"
            ).fetchone()[0]

            journal = db.execute(
                "SELECT COUNT(*) FROM journal"
            ).fetchone()[0]

            links = db.execute(
                "SELECT COUNT(*) FROM links"
            ).fetchone()[0]

            repairs = db.execute(
                "SELECT COUNT(*) FROM journal "
                "WHERE result_key='РЕМОНТ'"
            ).fetchone()[0]

            self.archive_summary.setText(
                f"Индекс DCM: {files}\n"
                f"Строк журнала: {journal}\n"
                f"Подтверждено связей: {links}\n"
                f"Строк со статусом «Ремонт»: {repairs}"
            )

        finally:
            db.close()

    def open_archive(self):
        if not self.save_record():
            return

        dialog = ArchiveDialog(
            self, self.archive_db
        )

        try:
            dialog.exec()
            requested = dialog.requested_open

        finally:
            dialog.shutdown()
            dialog.deleteLater()

        self.update_archive_summary()

        if requested:
            self.add_files([requested], True)

    def get_current_journal_link(self):
        if (
            self.path is None
            or self.record is None
            or self.stamp is None
        ):
            raise ValueError(
                "Сначала откройте DCM."
            )

        engine.verify_source(
            self.path, self.stamp
        )

        db = database_connect(self.archive_db)

        try:
            row = db.execute("""
                SELECT
                    j.*,
                    l.path AS linked_path,
                    l.confirmed AS confirmed_at
                FROM journal j
                INNER JOIN links l
                ON l.journal_id=j.id
                WHERE l.path=?
                  AND l.size=?
                  AND l.mtime=?
            """, (
                normalized_path(self.path),
                self.stamp[0],
                self.stamp[1]
            )).fetchone()

            if row is None:
                raise ValueError(
                    "Для этого снимка нет подтверждённой "
                    "связи с журналом.\n"
                    "Откройте архив Ctrl+J и подтвердите "
                    "соответствие."
                )

            return dict(row)

        finally:
            db.close()

    def show_current_link(self):
        try:
            row = self.get_current_journal_link()

            message = (
                f"Заключение: {row['report']}\n"
                f"Линия: {row['line']}\n"
                f"Стык: {row['joint']}\n"
                f"Размер: {row['dimension']}\n"
                f"Категория: {row['category']}\n"
                f"Клеймо: {row['welder']}\n"
                f"Результат: {row['result']}\n\n"
                f"Описание U:\n{row['defects']}\n\n"
                f"Подтверждено: {row['confirmed_at']}"
            )

            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(message)
            box.exec()

        except Exception as exc:
            self.error(exc)

    def transfer_journal_card(self):
        try:
            row = self.get_current_journal_link()

            if not self.save_record():
                return

            mapping = {
                "joint": row["joint"],
                "line": row["line"],
                "drawing": row["drawing"],
                "material": row["material"],
                "welder": row["welder"],
                "category": row["category"],
                "diameter": row["diameter"],
                "thickness": row["thickness"],
                "report": row["report"],
                "date": row["control_date"],
                "contractor": row["contractor"]
            }

            additions = {}
            conflicts = []

            for key, value in mapping.items():
                value = clean_text(value)

                if not value:
                    continue

                current = self.card_fields[
                    key
                ].text().strip()

                if not current:
                    additions[key] = value

                elif current != value:
                    conflicts.append(key)

            existing_u = self.journal_u.toPlainText().strip()

            new_u = row["defects"]

            if existing_u and new_u and existing_u != new_u:
                conflicts.append("Описание U")

            message = (
                f"Заключение: {row['report']}\n"
                f"Линия: {row['line']}\n"
                f"Стык: {row['joint']}\n\n"
                f"Заполняемых пустых полей: {len(additions)}\n"
                f"Расхождений: {len(conflicts)}\n\n"
                "Заполнить пустые поля карточки?\n"
                "Существующие значения не перезаписываются.\n"
                "Решение специалиста автоматически "
                "не изменяется."
            )

            answer = QMessageBox.question(
                self, APP_NAME, message
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

            for key, value in additions.items():
                self.card_fields[key].setText(value)

            if not existing_u and new_u:
                self.journal_u.setPlainText(new_u)

            self.record["journal_import"] = {
                "journal_id": row["id"],
                "row_number": row["row_number"],
                "source_report": row["report"],
                "source_result": row["result"],
                "source_u": row["defects"],
                "source_values": json.loads(
                    row["original_row"]
                ),
                "imported_at": time_now(),
                "conflicts": conflicts
            }

            if not self.save_record():
                return

            self.tabs.setCurrentIndex(2)

            text = (
                "Данные перенесены в карточку.\n"
                f"Результат в исходном журнале: "
                f"{row['result'] or 'не заполнен'}"
            )

            if conflicts:
                text += (
                    "\n\nОставлены существующие значения:\n"
                    + ", ".join(conflicts)
                )

            self.info_message(text)

        except Exception as exc:
            self.error(exc)

    def backup_archive(self):
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Резервная копия базы архива",
            str(
                Path.home()
                / (
                    "RedUsersLab_Archive_"
                    + datetime.now().strftime("%Y%m%d_%H%M")
                    + ".sqlite3"
                )
            ),
            "SQLite (*.sqlite3)"
        )

        if not target:
            return

        try:
            target = Path(target).resolve()

            if target.suffix.lower() != ".sqlite3":
                raise ValueError(
                    "Требуется расширение .sqlite3"
                )

            if target == self.archive_db.resolve():
                raise ValueError(
                    "Нельзя заменить рабочую базу."
                )

            if target.exists():
                raise ValueError(
                    "Выберите новое имя резервной копии."
                )

            source_db = database_connect(
                self.archive_db
            )

            destination_db = sqlite3.connect(
                str(target)
            )

            try:
                source_db.backup(destination_db)

            finally:
                destination_db.close()
                source_db.close()

            self.info_message(
                "Резервная копия базы создана.\n"
                "Карточки, разметка и DCM "
                "хранятся отдельно."
            )

        except Exception as exc:
            self.error(exc)

    def open_data_directory(self):
        try:
            os.startfile(
                str(self.data_dir.parent)
            )

        except Exception as exc:
            self.error(exc)

    def update_measurements(self):
        if hasattr(self.view, "measurement_scale"):
            self.view.measurement_scale = (
                self.scale.value()
            )
            self.view.update()

        super().update_measurements()

    def toggle_measurement_labels(self):
        self.view.show_measurements = (
            not self.view.show_measurements
        )

        self.view.update()

    def norm_from_card(self):
        value = self.card_fields[
            "thickness"
        ].text().strip().replace(",", ".")

        try:
            thickness = float(value)

            if (
                not math.isfinite(thickness)
                or not 0 < thickness <= 1000
            ):
                raise ValueError()

            self.norm_thickness.setValue(thickness)

        except ValueError:
            self.info_message(
                "Укажите номинальную толщину стенки."
            )
            return

        category = self.card_fields[
            "category"
        ].text().upper().strip()

        category = re.sub(
            r"[\s.\-_/]+", "", category
        )

        category = category.replace("А", "A")
        category = category.replace("В", "B")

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
            "VB": 3
        }

        self.norm_group.setCurrentIndex(
            groups.get(category, 0)
        )

        self.show_norm()

        if category not in groups:
            self.info_message(
                "Категория неоднозначна или не распознана.\n"
                "Выберите нормативную группу вручную."
            )


def main():
    app = QApplication(sys.argv)

    # Совместимость с сохранениями 1.4 и 1.5.0.
    app.setApplicationName("DefectVision")
    app.setOrganizationName("DefectVisionNDT")

    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(VERSION)

    app.setStyle("Fusion")

    app.setStyleSheet(
        engine.STYLE + """
        QProgressBar {
            background:#10151c;
            border:1px solid #364152;
            border-radius:5px;
            text-align:center;
            min-height:19px;
        }

        QProgressBar::chunk {
            background:#b52b2b;
            border-radius:4px;
        }

        QTableWidget {
            font-size:12px;
        }
        """
    )

    sys.excepthook = engine.exception_hook

    window = RedUsersLab151()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
