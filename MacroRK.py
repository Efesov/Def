"""RedUsersLab • запуск оригинального Протокол_РК в отдельном Excel на Windows."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from uuid import uuid4
from PySide6.QtCore import QStandardPaths, QTimer, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QCheckBox,
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
)

VERSION = "1.5.4.8"
DIGEST = "7e7c7f5c202a51b6f956aeb498bec1daf3189d0117a6422b4aab58f87b008749"


def verify(path):
    if (
        not path.is_file()
        or path.stat().st_size != 394416
        or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST
    ):
        raise ValueError(
            "Нужна исходная неизменённая книга «Макрос РК ТПИ цифра новый(1).xlsm» с образцом № 9889. Старая редакция и пересохранённые копии не подходят."
        )


def copy_checked(src, dst):
    # Native Windows file copy retains alternate streams, including zone information.
    import ctypes

    verify(src)
    copy = ctypes.WinDLL("kernel32", use_last_error=True).CopyFileW
    copy.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_int]
    copy.restype = ctypes.c_int
    if not copy(str(src), str(dst), 1):
        raise ctypes.WinError(ctypes.get_last_error())
    verify(dst)


def template(parent):
    if getattr(sys, "frozen", False):
        bundled = Path(sys._MEIPASS) / "RK.xlsm"
        if bundled.is_file():
            verify(bundled)
            return bundled
    folder = (
        Path(
            QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.AppLocalDataLocation
            )
        )
        / "Macros"
    )
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / "RK_9889.xlsm"
    if dst.exists():
        verify(dst)
        return dst
    name, _ = QFileDialog.getOpenFileName(
        parent, "Однократное подключение макроса РК", "", "Excel (*.xlsm)"
    )
    if not name:
        return None
    temp = folder / (uuid4().hex + ".xlsm")
    try:
        copy_checked(Path(name), temp)
        temp.rename(dst)
    finally:
        temp.unlink(missing_ok=True)
    return dst


def prepare(row):
    c = json.loads(row["original_row"])
    if not isinstance(c, list) or len(c) < 26:
        raise ValueError("Неполная строка журнала")
    c = [str(v if v is not None else "").strip() for v in (c + [""] * 32)[:32]]
    for col in "BCDFHIJLMNOPQRSUV":
        if not c[ord(col) - 65]:
            raise ValueError(
                f"В журнале пустой столбец {col}. Заполните его и повторите импорт."
            )
    if c[18] != row["report"] or c[9] != row["joint"]:
        raise ValueError("Номер или стык не совпадает с исходной строкой")
    if (
        not re.fullmatch(r"[\w .()№/\-]+", c[18])
        or c[18].endswith(".")
        or c[18].startswith(".")
        or len(c[18]) > 100
    ):
        raise ValueError("Проверьте номер заключения в S")
    if re.match(r"^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)", c[18], re.I):
        raise ValueError("Недопустимое имя файла")
    for i in [11, 12, 13, 14, 21]:
        try:
            x = float(c[i].replace(",", "."))
        except ValueError:
            raise ValueError(f"Проверьте число в столбце {chr(65+i)}") from None
        if not math.isfinite(x) or x <= 0:
            raise ValueError("Диаметры, толщины и V должны быть положительными")
        c[i] = x
    if not c[21].is_integer() or c[21] > 500:
        raise ValueError("Проверьте количество экспозиций V")
    c[21] = int(c[21])
    try:
        c[2] = datetime.strptime(c[2], "%d.%m.%Y")
    except ValueError:
        raise ValueError("В столбце C ожидается дата ДД.ММ.ГГГГ") from None
    if len(c[20].split(";;")) > 101 or re.search(r"(?:^|;;)\s*\d{2,}\)", c[20]):
        raise ValueError(
            "Строка U выходит за возможности исходного VBA. Проверьте номера экспозиций и количество записей."
        )
    if any(not 1 <= int(n) <= c[21] for n in re.findall(r"(?:^|;;)\s*(\d+)\)", c[20])):
        raise ValueError("Номер экспозиции в U не соответствует V")
    if c[20].upper() == "ДНО" and c[17].upper() in ("РЕМОНТ", "НЕ ГОДЕН"):
        raise ValueError("Сверьте R и U. Для ремонта указано ДНО.")
    return c


def fill(sheet, c):
    fill_many(sheet, [c])


def fill_many(sheet, rows):
    sheet.Activate()
    sheet.Range("A2:AF303").ClearContents()
    for index, c in enumerate(rows, 2):
        put_row(sheet, index, c)
    sheet.Range("S2" if len(rows) == 1 else f"S2:S{len(rows)+1}").Select()


def put_row(sheet, index, c):
    for n, v in enumerate(c, 1):
        if v == "":
            continue
        cell = sheet.Cells(index, n)
        if isinstance(v, str):
            cell.NumberFormat = "@"
            cell.Value2 = v
            if cell.HasFormula or str(cell.Value2) != v:
                raise ValueError(f"Excel изменил текст в столбце {n}")
        elif isinstance(v, datetime):
            cell.NumberFormat = "dd.mm.yyyy"
            cell.Value2 = (v - datetime(1899, 12, 30)).days
        else:
            cell.Value2 = v


def generate(src, folder, c):
    return generate_many(src, folder, [c])


def ensure_unique(rows):
    if not rows:
        raise ValueError("Отметьте хотя бы одну строку.")
    names = set()
    for c in rows:
        name = c[18].replace("/", "-").casefold()
        if name in names:
            raise ValueError(
                f"Повтор имени файла {c[18]}. Снимите отметку с одной из строк."
            )
        names.add(name)


def generate_many(src, folder, rows):
    ensure_unique(rows)
    import pythoncom
    from win32com.client import DispatchEx

    pythoncom.CoInitialize()
    try:
        with tempfile.TemporaryDirectory(prefix="RUL_RK_") as tmp:
            root = Path(tmp)
            file = root / "RK.xlsm"
            copy_checked(src, file)
            out = root / "заключения"
            prefix = rows[0][18].replace("/", "-") if len(rows) == 1 else "RK"
            files = []
            xl = DispatchEx("Excel.Application")
            book = sheet = result = None
            try:
                # Follow the user's Excel Trust Center policy. Do not enable blocked macros.
                xl.AutomationSecurity = 2
                xl.Visible = True
                xl.EnableEvents = False
                with suppress(Exception):
                    xl.IgnoreRemoteRequests = True
                book = xl.Workbooks.Open(
                    str(file), UpdateLinks=0, ReadOnly=True, AddToMru=False
                )
                sheet = book.Worksheets("Start")
                fill_many(sheet, rows)
                xl.Run("'RK.xlsm'!Протокол_РК")
                xl.AutomationSecurity = 3
                for c in rows:
                    stem = c[18].replace("/", "-")
                    xlsb = out / (stem + ".xlsb")
                    pdf = out / (stem + ".pdf")
                    if not xlsb.is_file():
                        continue
                    result = xl.Workbooks.Open(
                        str(xlsb), UpdateLinks=0, ReadOnly=True, AddToMru=False
                    )
                    form = result.Worksheets("заключение РК")
                    for addr, v in [
                        ("G3", "ЗАКЛЮЧЕНИЕ № " + c[18]),
                        ("B21", c[9]),
                        ("C21", c[3]),
                        ("P6", c[5]),
                    ]:
                        if str(form.Range(addr).Value2).strip() != v:
                            raise ValueError(
                                f"{stem} — расхождение с журналом в {addr}."
                            )
                    form.ExportAsFixedFormat(0, str(pdf), 0, False, False)
                    result.Close(False)
                    form = result = None
                    if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF-"):
                        raise ValueError(f"Не получен PDF для {stem}")
                    files.extend((xlsb, pdf))
                if not files:
                    raise ValueError(
                        "Нет готовых заключений. Проверьте выделение на листе Start и доступность VBA."
                    )
            finally:
                with suppress(Exception):
                    xl.DisplayAlerts = False
                for wb in (result, book):
                    if wb is not None:
                        with suppress(Exception):
                            wb.Close(False)
                wb = None
                with suppress(Exception):
                    xl.DisplayAlerts = True
                    xl.EnableEvents = True
                    xl.IgnoreRemoteRequests = False
                    if xl.Workbooks.Count == 0:
                        xl.Quit()
                form = sheet = book = result = xl = None
            # Only publish a complete pair. New output folder for every invocation.
            dest = Path(tempfile.mkdtemp(prefix=prefix + "_", dir=folder))
            try:
                for f in files:
                    with (dest / f.name).open("xb") as target:
                        target.write(f.read_bytes())
            except Exception:
                for f in files:
                    (dest / f.name).unlink(missing_ok=True)
                dest.rmdir()
                raise
            return dest
    finally:
        pythoncom.CoUninitialize()


class Dialog(QDialog):
    def __init__(self, parent, row, c):
        super().__init__(parent)
        self.setWindowTitle("RedUsersLab   /   Макрос РК")
        self.setMinimumWidth(550)
        self.job = None
        self.c = c
        self.layout_main = QVBoxLayout(self)

        def line(s):
            w = QLabel()
            w.setTextFormat(Qt.TextFormat.PlainText)
            w.setWordWrap(True)
            w.setText(s)
            self.layout_main.addWidget(w)
            return w

        self.grid = None
        self.special = QCheckBox("В столбце AF указано «П» (для техкарты РК-02)")
        if isinstance(row, list):
            self.resize(930, 560)
            self.title = line("")
            self.title.setStyleSheet("font-size:17px;color:#68dfc7;font-weight:bold")
            self.grid = QTableWidget(len(row), 8)
            self.grid.setHorizontalHeaderLabels(
                [
                    "В PDF",
                    "Строка",
                    "Заключение",
                    "Линия",
                    "Стык",
                    "AF · П",
                    "Решение",
                    "Описание U / проверка",
                ]
            )
            self.grid.verticalHeader().hide()
            self.grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self.layout_main.addWidget(self.grid, 1)
            for i, r in enumerate(row):
                try:
                    data = prepare(r)
                    note = data[20]
                except ValueError as exc:
                    data = None
                    note = str(exc)
                self.c.append(data)
                for col, val in enumerate(
                    (
                        "",
                        r["row_number"],
                        r["report"],
                        r["line"],
                        r["joint"],
                        "",
                        r["result"],
                        note,
                    )
                ):
                    item = QTableWidgetItem(str(val))
                    item.setToolTip(str(val))
                    if col in (0, 5):
                        item.setFlags(
                            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
                            if data
                            else Qt.ItemFlag.NoItemFlags
                        )
                        item.setCheckState(
                            Qt.CheckState.Checked
                            if data and (col == 0 or data[31] == "П")
                            else Qt.CheckState.Unchecked
                        )
                    if data is None and col == 7:
                        from PySide6.QtGui import QColor

                        item.setForeground(QColor("#ff977c"))
                    self.grid.setItem(i, col, item)
            for i, width in enumerate((58, 72, 151, 154, 80, 62, 100)):
                self.grid.setColumnWidth(i, width)
            self.grid.horizontalHeader().setStretchLastSection(True)
            self.grid.itemChanged.connect(self.count_rows)
            self.count_rows()
        else:
            line(f"{c[18]}    •    {c[5]}    /    {c[9]}").setStyleSheet(
                "font-size:18px;color:#68dfc7;font-weight:bold"
            )
            line(
                f"Журнал • строка {row['row_number']}    |    {c[2]:%d.%m.%Y}    |    {c[21]} эксп.\n{c[3]}\nРешение в R — {c[17]}\nОписание в U — {c[20]}"
            )
            self.special.setChecked(c[31] == "П")
            self.layout_main.addWidget(self.special)
        line(
            "В окне Excel «Выделить нужные стыки» выделите мышью любую ячейку каждой нужной строки или протяните диапазон. Ctrl добавляет отдельные области. Нажмите ОК и подтвердите «Выполнено!»."
        )
        line(
            "Проверьте техкарту, условия контроля, реквизиты и ФИО в полученном бланке. VBA может пересчитать число участков. Подписи программа не добавляет."
        )
        self.info = line(
            "Требуется настольный Microsoft Excel с разрешённым запуском этой книги."
        )
        self.start = QPushButton("Выбрать папку и запустить макрос   •   XLSB + PDF")
        self.start.clicked.connect(self.launch)
        self.layout_main.addWidget(self.start)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)

    def chosen(self):
        if self.grid is None:
            c = list(self.c)
            c[31] = "П" if self.special.isChecked() else ""
            return [c]
        rows = []
        for i, data in enumerate(self.c):
            if data and self.grid.item(i, 0).checkState() == Qt.CheckState.Checked:
                c = list(data)
                c[31] = (
                    "П"
                    if self.grid.item(i, 5).checkState() == Qt.CheckState.Checked
                    else ""
                )
                rows.append(c)
        return rows

    def count_rows(self, *args):
        n = len(self.chosen())
        self.title.setText(
            f"К выгрузке {n} из {len(self.c)}   •   С ошибками {self.c.count(None)}   •   На листе Start строки со 2 по {n+1}"
            if n
            else "Нет выбранных строк для выгрузки"
        )

    def launch(self):
        if os.name != "nt":
            self.info.setText("Запуск VBA доступен в Windows с Microsoft Excel.")
            return
        try:
            rows = self.chosen()
            ensure_unique(rows)
            src = template(self)
            if not src:
                return
            folder = QFileDialog.getExistingDirectory(self, "Куда сохранить заключение")
            if not folder:
                return
            self.sent = rows
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.job = self.pool.submit(generate_many, src, folder, rows)
            self.start.setEnabled(False)
            self.special.setEnabled(False)
            if self.grid is not None:
                self.grid.setEnabled(False)
            self.info.setText(
                "В Excel выделите мышью нужные строки на листе Start. Не закрывайте Excel вручную."
            )
            self.timer.start(250)
        except Exception as exc:
            self.info.setText(str(exc))

    def poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        job, self.job = self.job, None
        self.pool.shutdown(wait=False)
        self.start.setEnabled(True)
        self.special.setEnabled(True)
        if self.grid is not None:
            self.grid.setEnabled(True)
        try:
            dest = job.result()
        except Exception as exc:
            self.info.setText(
                "Excel не завершил экспорт. Проверьте доступность Excel и разрешение на запуск этой книги. "
                + str(exc)
            )
            return
        missed = [
            c[18]
            for c in self.sent
            if not (dest / (c[18].replace("/", "-") + ".pdf")).is_file()
        ]
        self.info.setText(
            f"Готово {len(self.sent)-len(missed)} из {len(self.sent)}. {dest}"
        )
        if missed:
            QMessageBox.warning(
                self, "Частичный выбор в Excel", "Не сформированы\n" + ", ".join(missed)
            )
        with suppress(OSError):
            os.startfile(str(dest))

    def reject(self):
        if self.job is None:
            super().reject()

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
        else:
            super().closeEvent(event)


def show(parent, row):
    if row is None:
        raise ValueError("Выберите строку журнала")
    Dialog(parent, row, [] if isinstance(row, list) else prepare(row)).exec()
