"""RedUsersLab • автоматическое заполнение оригинального бланка РК в Excel для Windows."""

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
from PySide6.QtCore import QSettings, QStandardPaths, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication,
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

VERSION = "1.5.4.9"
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


def decimal_text(x):
    return format(x, ".14g").replace(".", ",")


def exposure_settings(d, t):
    # Таблица из Протокол_РК. Если в исходнике ветка не задаёт режим,
    # не переносим параметры предыдущего стыка.
    machine = "Март-200"
    voltage, current = 200, "1,5"
    if d <= 100:
        duration = "18 сек." if t <= 5 else "36 сек." if t <= 9 else "2 мин."
        if t > 9:
            voltage = 240
    elif d <= 400:
        if t > 13:
            raise ValueError(
                "Для этого типоразмера в исходном макросе нет режима экспозиции."
            )
        duration = str((35 if d <= 250 else 65) + (20 if t > 8 else 0)) + " сек."
    elif d <= 1500:
        machine = "RayCraft XS-250" if t <= 8 else "RayCraft XS-300"
        if d <= 800:
            duration = ("3" if t <= 8 else "6" if t <= 13 else "12") + " мин."
        else:
            duration = ("8" if t <= 8 else "12" if t <= 13 else "15") + " мин."
        voltage, current = (240, "1,5") if d <= 800 and t <= 8 else (220, "3,0")
    else:
        machine = "Март-200; Денситометр ДП 5004, Рег.№42962-09; Негатоскоп НС 100х240 СД АРГО №73-1"
        current, duration = "3,0", "30 мин."
    return {
        "J14": "Рентгеновский аппарат " + machine,
        "H13": str(voltage) + " кВ",
        "L13": current + " мА",
        "O13": duration,
    }


def sensitivity(category, d, t):
    second = category.replace("l", "I").replace("|", "I").endswith(("-I", "-II"))
    limits = (5, 9, 12, 20, 30, 40, 50, 70, 100, 140, 200, 300)
    values = (
        (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1, 1.25, 1.5, 2, 2.5)
        if second
        else (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1, 1.25, 1.5, 2, 2.5)
    )
    for bound, value in zip(limits, values):
        if t * (2 if d < 90 else 1) <= bound:
            return decimal_text(value) + "; 2,3-3,0"
    raise ValueError("Нет чувствительности в таблице макроса.")


def report_cells(c):
    d, t, n = c[11], c[12], c[21]
    circumference = d * 3.1415926
    step = next((x for x in (100, 150, 200, 240, 300) if circumference / n <= x), None)
    if step is None:
        step = 300
        n = math.ceil(circumference / step)
    if not 1 <= n <= 500:
        raise ValueError("Проверьте диаметр и количество экспозиций.")
    desc = [""] * n
    notes = [""] * n
    coords = d > 88
    if c[20].upper() != "ДНО":
        for raw in c[20].split(";;"):
            item = raw.strip()
            if not item:
                continue
            span = re.fullmatch(r"\(\s*(\d+)\s*-\s*(\d+)\s*\)\s*(.+)", item, re.S)
            number = re.fullmatch(r"(\d+)\)\s*(.+)", item, re.S)
            if span:
                coords = True
                start, end = map(int, span.groups()[:2])
                if start >= n * step or end > n * step or (end and end < start):
                    raise ValueError("Проверьте координаты U — " + item)
                for j in range(
                    start // step,
                    (end - 1) // step + 1 if end > start else start // step + 1,
                ):
                    desc[j] += span[3] + "; "
                    if ">" in span[3]:
                        b = min(end, step * (j + 1))
                        notes[
                            j
                        ] += f"({max(start,j*step)}-{0 if b>circumference else b}); "
            elif number:
                if not 1 <= int(number[1]) <= n:
                    raise ValueError("Номер экспозиции вне диапазона")
                desc[int(number[1]) - 1] += number[2] + ";"
            elif item.startswith("("):
                raise ValueError("Не удалось разобрать интервал U — " + item)
            else:
                desc[0] += item + ";"
        if not any(desc):
            raise ValueError("Пустое описание в U.")
    if ">" in c[20] and c[17].upper() == "ГОДЕН":
        raise ValueError(
            "В журнале указано «Годен», а в U есть знак >. Сверьте запись."
        )
    split = c[17].upper() == "НЕ ГОДЕН"
    if split and not any(">" in v for v in desc):
        raise ValueError("В U не указаны участки для решения «НЕ ГОДЕН».")
    date = (c[2] - datetime(1899, 12, 30)).days
    tech = "01" if c[31] != "П" and d <= 90 and n < 5 else "02"
    fields = exposure_settings(d, t)
    fields.update(
        {
            "G3": "ЗАКЛЮЧЕНИЕ № " + c[18],
            "P5": c[1],
            "P6": c[5],
            "P7": c[8],
            "I6": date,
            "R23": date,
            "R25": date,
            "P12": c[2].strftime("%d.%m.%Y"),
            "J11": "ТК-ТПИ-РК-" + tech + ";",
            "J12": "",
            "R13": "0,027 мм",
            "B21": c[9],
            "C21": c[3],
            "E21": " - ".join(
                decimal_text(c[k]) + "x" + decimal_text(c[k + 1]) for k in (11, 13)
            ),
            "G21": c[15],
            "H21": c[16],
            "I21": c[7],
            "P21": c[17],
            "V16": int(d < 100 or c[21] == 1),
            "V17": int(d >= 100 and c[21] != 1),
        }
    )
    # Строки J15 и J16 уже заполнены в проверенном оригинале.
    sens = sensitivity(c[8], d, t)
    detail = {}
    for j, text in enumerate(desc):
        k = str(j + 21)
        pos = text.find(";", 44)
        if len(text) > 55 and pos >= 0:
            text = text[: pos + 1] + "\n" + text[pos + 1 :]
        detail["A" + k] = j + 1
        detail["J" + k] = f"{step*j}-{step*(j+1) if j+1<n else 0}" if coords else j + 1
        detail["L" + k] = sens
        detail["M" + k] = text.strip() or "Дефектов не обнаружено"
        if split:
            detail["P" + k] = "НЕ ГОДЕН" if ">" in text else "ГОДЕН"
        if notes[j]:
            detail["R" + k] = notes[j].strip()
    return fields, detail, n, split


def put(form, addr, value):
    cell = form.Range(addr)
    if isinstance(value, str):
        cell.NumberFormat = "@"
    cell.Value2 = value
    if cell.HasFormula or (value != "" and cell.Value2 != value):
        raise ValueError(f"Excel изменил значение в {addr}.")


def build_blank(source, target):
    """RK3. Repackage the verified form with its artwork, without Excel Sheet.Copy."""
    from zipfile import ZipFile, ZIP_DEFLATED
    from xml.dom.minidom import parseString

    verify(source)
    parts = {
        "_rels/.rels", "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
        "xl/worksheets/sheet2.xml", "xl/worksheets/_rels/sheet2.xml.rels",
        "xl/styles.xml", "xl/theme/theme1.xml", "xl/sharedStrings.xml",
        "xl/drawings/drawing2.xml", "xl/drawings/vmlDrawing2.vml",
        "xl/drawings/_rels/drawing2.xml.rels", "xl/media/image1.png",
        "xl/printerSettings/printerSettings2.bin",
        *(f"xl/ctrlProps/ctrlProp{i}.xml" for i in range(2, 10)),
    }
    with ZipFile(source) as src:
        data = {p: src.read(p) for p in parts}
        types = parseString(src.read("[Content_Types].xml"))
    for entry in list(types.getElementsByTagName("Override")):
        name = entry.getAttribute("PartName").lstrip("/")
        if name not in parts:
            entry.parentNode.removeChild(entry)
        elif name == "xl/workbook.xml":
            entry.setAttribute("ContentType", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml")
    data["[Content_Types].xml"] = types.toxml(encoding="utf-8")
    for path in ("_rels/.rels", "xl/_rels/workbook.xml.rels"):
        rels = parseString(data[path])
        for rel in list(rels.getElementsByTagName("Relationship")):
            dest = rel.getAttribute("Target")
            if (dest if path == "_rels/.rels" else "xl/" + dest) not in parts:
                rel.parentNode.removeChild(rel)
        data[path] = rels.toxml(encoding="utf-8")

    data["xl/workbook.xml"] = (
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<bookViews><workbookView activeTab="0"/></bookViews>'
        '<sheets><sheet name="Образец РК" sheetId="9" r:id="rId2"/></sheets>'
        '<definedNames><definedName name="_xlnm.Print_Area" localSheetId="0">'
        "'Образец РК'!$A$1:$S$42</definedName></definedNames></workbook>"
    ).encode("utf-8")

    # Preserve Excel extension namespaces, including controls and rich text.
    sheet = parseString(data["xl/worksheets/sheet2.xml"])
    sheet.getElementsByTagName("sheetPr")[0].removeAttribute("codeName")
    sheet.getElementsByTagName("sheetView")[0].setAttribute("tabSelected", "1")
    strings = parseString(data["xl/sharedStrings.xml"])
    items = list(strings.getElementsByTagName("si"))
    refs = [cell.getElementsByTagName("v")[0].firstChild
            for cell in sheet.getElementsByTagName("c") if cell.getAttribute("t") == "s"]
    used = sorted({int(node.data) for node in refs})
    remap = {old: str(i) for i, old in enumerate(used)}
    for node in refs:
        node.data = remap[int(node.data)]
    for i, item in enumerate(items):
        if i not in remap:
            strings.documentElement.removeChild(item)
    strings.documentElement.setAttribute("count", str(len(refs)))
    strings.documentElement.setAttribute("uniqueCount", str(len(used)))
    data["xl/sharedStrings.xml"] = strings.toxml(encoding="utf-8")
    data["xl/worksheets/sheet2.xml"] = sheet.toxml(encoding="utf-8")
    with ZipFile(target, "x", ZIP_DEFLATED) as out:
        for path, content in data.items():
            out.writestr(path, content)


def export_one(excel, blank_path, plan, root, stem):
    fields, detail, n, split = plan
    result = None
    stage = "Открытие однолистового бланка RK3"
    try:
        result = excel.Workbooks.Open(
            str(blank_path), UpdateLinks=0, ReadOnly=True, AddToMru=False
        )
        if result.Sheets.Count != 1 or result.Worksheets.Count != 1:
            raise RuntimeError("Ожидался один лист с бланком")
        form = result.Worksheets("Образец РК")
        if result.HasVBProject or result.LinkSources(1):
            raise RuntimeError("В бланке остались макросы или внешние связи")
        form.Name = "заключение РК"
        stage = "Заполнение бланка"
        for addr, value in fields.items():
            put(form, addr, value)
        if split:
            group = form.Range("P21:Q22")
            group.UnMerge()
            group.HorizontalAlignment = 7
            group.VerticalAlignment = -4108
            group.WrapText = True
            group.Borders(12).LineStyle = 1
        for _ in range(n - 2):
            form.Range("A22").EntireRow.Insert(Shift=-4121, CopyOrigin=0)
        for addr, value in detail.items():
            put(form, addr, value)
        for i in range(21, 21 + n):
            if detail["M" + str(i)] != "Дефектов не обнаружено":
                form.Range(f"M{i}").EntireRow.AutoFit()
        form.PageSetup.PrintArea = "$A$1:$S$" + str(40 + max(2, n))
        form.Calculate()
        xlsb = root / (stem + ".xlsb")
        pdf = root / (stem + ".pdf")
        stage = "Сохранение XLSB"
        result.SaveAs(str(xlsb), 50)
        stage = "Печать PDF"
        form.ExportAsFixedFormat(0, str(pdf), 0, False, False)
        if not xlsb.stat().st_size or not pdf.read_bytes().startswith(b"%PDF-"):
            raise OSError("Не получена пара XLSB и PDF.")
    except Exception as exc:
        raise RuntimeError(f"{stage} — {exc}") from exc
    finally:
        if result is not None:
            with suppress(Exception):
                result.Close(False)
    return xlsb, pdf


def generate_many(src, folder, rows, progress=None):
    ensure_unique(rows)
    plans = [report_cells(c) for c in rows]
    import pythoncom
    from win32com.client import DispatchEx

    with tempfile.TemporaryDirectory(prefix="RUL_RK_") as tmp:
        pythoncom.CoInitialize()
        excel = None
        try:
            root = Path(tmp)
            file = root / "RK.xlsm"
            copy_checked(src, file)
            blank = root / "FormRK.xlsx"
            build_blank(file, blank)
            excel = DispatchEx("Excel.Application")
            excel.AutomationSecurity = 3
            excel.Visible = False
            excel.DisplayAlerts = False
            excel.EnableEvents = False
            excel.AskToUpdateLinks = False
            prefix = rows[0][18].replace("/", "-") if len(rows) == 1 else "RK"
            dest = Path(tempfile.mkdtemp(prefix=prefix + "_", dir=folder))
            for i, (c, plan) in enumerate(zip(rows, plans)):
                stem = c[18].replace("/", "-")
                complete = False
                try:
                    files = export_one(excel, blank, plan, root, stem)
                    for f in files:
                        with (dest / f.name).open("xb") as target:
                            target.write(f.read_bytes())
                    complete = True
                    remember_pair(c, dest, stem)
                    if progress is not None:
                        progress[0] = i + 1
                except Exception as exc:
                    for ext in (() if complete else (".pdf", ".xlsb")):
                        with suppress(OSError):
                            (dest / (stem + ext)).unlink(missing_ok=True)
                    import traceback
                    with suppress(OSError):
                        (dest / "RK-error.txt").write_text(
                            f"REPORT · {stem} · {i}/{len(rows)}\n" + traceback.format_exc(),
                            encoding="utf-8-sig",
                        )
                    if complete:
                        raise RuntimeError(f"{stem} — файлы сохранены, ошибка реестра {exc}. Папка {dest}") from exc
                    raise RuntimeError(
                        f"{stem} — {exc}. Готово {i} из {len(rows)}. Папка {dest}"
                    ) from exc
            return dest
        finally:
            if excel is not None:
                with suppress(Exception):
                    excel.Quit()
            excel = None
            pythoncom.CoUninitialize()


def registry_path():
    root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    if not root:
        raise OSError("Недоступна папка данных пользователя")
    Path(root).mkdir(parents=True, exist_ok=True)
    return Path(root) / "reports.sqlite3"


def registry(sql, args=()):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(str(registry_path()), timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY, created TEXT, number TEXT, key TEXT,
            line TEXT, joint TEXT, decision TEXT, pdf TEXT UNIQUE, xlsb TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS reports_key ON reports(key)")
        return db.execute(sql, args).fetchall()


def report_id(value):
    text = value.upper().strip().translate(str.maketrans("ТПИРК–—/", "TPIPK---"))
    match = re.fullmatch(r"TPI[-_]?PK[-_]?([0-9]+)", re.sub(r"\s+", "", text))
    return "TPI-PK-" + match[1] if match else text


def repeated(rows):
    existing = {r[0] for r in registry("SELECT DISTINCT key FROM reports")}
    return [c[18] for c in rows if report_id(c[18]) in existing]


def remember_pair(c, dest, stem):
    pdf, xlsb = (dest / (stem + ext) for ext in (".pdf", ".xlsb"))
    if not pdf.stat().st_size or not xlsb.stat().st_size:
        raise OSError("Не удалось проверить сохранённые файлы")
    registry("""INSERT INTO reports(created,number,key,line,joint,decision,pdf,xlsb)
                VALUES (?,?,?,?,?,?,?,?)""",
             (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), c[18], report_id(c[18]),
              c[5], c[9], c[17], str(pdf.absolute()), str(xlsb.absolute())))


class ReportHistory(QDialog):
    def __init__(self, parent, folder=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QLineEdit, QSplitter, QWidget, QListWidget
        self.setWindowTitle("RedUsersLab   /   Реестр заключений")
        self.resize(1250, 770)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        title = QLabel("Реестр заключений")
        title.setStyleSheet("font-size:19px;font-weight:bold;color:#6ce4d0")
        top.addWidget(title)
        top.addStretch()
        self.count = QLabel()
        top.addWidget(self.count)
        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        left = QWidget()
        box = QVBoxLayout(left)
        box.setContentsMargins(0, 0, 5, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Номер, линия, стык, дата, решение…")
        box.addWidget(self.search)
        self.recent = QCheckBox("Только текущая партия")
        self.recent.setVisible(folder is not None)
        self.recent.setChecked(folder is not None)
        box.addWidget(self.recent)
        self.items = QListWidget()
        self.items.setStyleSheet("QListWidget::item{padding:9px} QListWidget::item:selected{background:#14665e}")
        box.addWidget(self.items, 1)
        splitter.addWidget(left)
        right = QWidget()
        panel = QVBoxLayout(right)
        panel.setContentsMargins(5, 0, 0, 0)
        self.caption = QLabel()
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        self.caption.setWordWrap(True)
        panel.addWidget(self.caption)
        self.doc = self.viewer = None
        try:
            from PySide6.QtPdf import QPdfDocument
            from PySide6.QtPdfWidgets import QPdfView
        except ImportError:
            panel.addWidget(QLabel("Просмотр Qt PDF недоступен. Используйте кнопку «Открыть PDF»."), 1)
        else:
            from PySide6.QtCore import QBuffer
            # Keep the device alive for lazy rendering, without locking the source PDF.
            self.pdf_buffer = QBuffer(self)
            self.doc = QPdfDocument(self)
            self.viewer = QPdfView()
            self.viewer.setDocument(self.doc)
            self.viewer.setPageMode(QPdfView.PageMode.MultiPage)
            self.viewer.setZoomMode(QPdfView.ZoomMode.FitToWidth)
            panel.addWidget(self.viewer, 1)
        splitter.addWidget(right)
        splitter.setSizes([325, 925])
        bar = QHBoxLayout()
        panel.addLayout(bar)
        self.buttons = []
        for label, kind in (("Открыть PDF","pdf"), ("Папка","folder")):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, k=kind: self.open_path(k))
            bar.addWidget(button)
            self.buttons.append(button)
        if self.viewer is not None:
            for label, mode in (("Вписать", QPdfView.ZoomMode.FitInView),
                                ("По ширине", QPdfView.ZoomMode.FitToWidth)):
                button = QPushButton(label)
                button.clicked.connect(lambda checked=False, m=mode: self.viewer.setZoomMode(m))
                bar.addWidget(button)
        bar.addStretch()
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        bar.addWidget(close)
        self.folder = Path(folder).absolute() if folder else None
        self.rows = registry("SELECT * FROM reports ORDER BY id DESC")
        self.search.textChanged.connect(self.refresh)
        self.recent.toggled.connect(self.refresh)
        self.items.currentRowChanged.connect(self.select)
        self.refresh()

    def refresh(self, *args):
        words = self.search.text().casefold().split()
        self.items.blockSignals(True)
        self.items.clear()
        self.matches = []
        for row in self.rows:
            if self.recent.isChecked() and Path(row["pdf"]).parent != self.folder:
                continue
            label = ("{number}   ·   {joint}\n{line}   ·   {decision}\n{created}").format(**dict(row))
            if all(word in label.casefold() for word in words):
                self.matches.append(row)
                self.items.addItem(label)
        self.items.blockSignals(False)
        self.count.setText(f"Показано {len(self.matches)} из {len(self.rows)}")
        if self.matches:
            self.items.setCurrentRow(0)
        else:
            self.select(-1)

    def release_preview(self):
        if self.doc is not None:
            self.doc.close()
            self.pdf_buffer.close()
            self.pdf_buffer.setData(b"")

    def select(self, index):
        self.release_preview()
        self.caption.setToolTip("")
        self.path = None
        for button in self.buttons:
            button.setEnabled(False)
        if index < 0:
            self.caption.setText("Нет совпадений" if self.rows else "Здесь появятся заключения, созданные в REPORT.")
            return
        row = self.matches[index]
        self.path = Path(row["pdf"])
        text = f"{row['number']}    /    {row['line']}    /    {row['joint']}    ·    {row['created']}"
        self.caption.setToolTip(str(self.path))
        self.buttons[1].setEnabled(self.path.parent.is_dir())
        if not self.path.is_file():
            text += "\nPDF перемещён или недоступен"
        else:
            self.buttons[0].setEnabled(True)
            if self.doc is not None:
                from PySide6.QtCore import QIODevice
                try:
                    self.pdf_buffer.setData(self.path.read_bytes())
                    if not self.pdf_buffer.open(QIODevice.OpenModeFlag.ReadOnly):
                        raise OSError("Не удалось открыть буфер")
                    self.doc.load(self.pdf_buffer)
                    if self.doc.pageCount() == 0:
                        raise ValueError("Нет доступных страниц")
                except (OSError, ValueError, MemoryError) as exc:
                    self.release_preview()
                    text += f"\nНе удалось прочитать PDF — {exc}"
        if not Path(row["xlsb"]).is_file():
            text += "\nXLSB перемещён или недоступен"
        self.caption.setText(text)

    def open_path(self, kind):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        if self.path is None:
            return
        target = self.path if kind == "pdf" else self.path.parent
        if not target.exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            QMessageBox.warning(self, "REPORT", "Не удалось открыть " + str(target))

    def done(self, result):
        self.release_preview()
        super().done(result)


def show_history(parent, folder=None):
    dialog = ReportHistory(parent, folder)
    dialog.exec()
    dialog.deleteLater()


class Dialog(QDialog):
    def __init__(self, parent, row, c):
        super().__init__(parent)
        self.setWindowTitle("RedUsersLab   /   Макрос РК · REPORT")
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
                    "Экспорт",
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
                    report_cells(data)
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
            "Excel работает в фоне. Проверьте техкарту, условия контроля, распределение индикаций, решение и реквизиты до подписания."
        )
        self.info = line("REPORT · Для экспорта требуется настольный Microsoft Excel.")
        self.pick = QPushButton("Изменить папку сохранения")
        self.pick.clicked.connect(self.pick_folder)
        self.layout_main.addWidget(self.pick)
        self.start = QPushButton("Сформировать XLSB и PDF")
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
        self.title.setText(
            f"Выбрано {len(self.chosen())} из {len(self.c)}   •   Строк с ошибками {self.c.count(None)}"
        )

    def pick_folder(self):
        prefs = QSettings()
        folder = QFileDialog.getExistingDirectory(
            self, "Папка для заключений", prefs.value("MacroRK/output", "")
        )
        if folder:
            prefs.setValue("MacroRK/output", folder)
            self.info.setText(folder)
        return folder

    def launch(self):
        if self.job is not None:
            return
        try:
            rows = self.chosen()
            ensure_unique(rows)
            for c in rows:
                report_cells(c)
            if sys.platform != "win32":
                self.info.setText("Требуется Windows с Microsoft Excel.")
                return
            duplicates = repeated(rows)
            if duplicates:
                names = ", ".join(duplicates[:8])
                if len(duplicates) > 8:
                    names += f" и ещё {len(duplicates)-8}"
                if QMessageBox.question(
                    self, "Повторный экспорт",
                    f"В реестре уже есть {len(duplicates)} из {len(rows)}.\n{names}\n"
                    "Сохранить всю выбранную партию в новой папке? Старые файлы сохранятся.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                ) != QMessageBox.StandardButton.Yes:
                    self.info.setText("Экспорт отменён. Можно изменить выбор.")
                    return
            src = template(self)
            if not src:
                return
            folder = QSettings().value("MacroRK/output", "")
            if not folder or not Path(folder).is_dir():
                folder = self.pick_folder()
            if not folder:
                return
            self.sent = rows
            self.progress = [0]
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.job = self.pool.submit(generate_many, src, folder, rows, self.progress)
            self.controls(False)
            self.timer.start(250)
            self.poll()
        except Exception as exc:
            self.info.setText(str(exc))

    def controls(self, enabled):
        for w in (self.pick, self.start, self.special, self.grid):
            if w is not None:
                w.setEnabled(enabled)

    def poll(self):
        if self.job is None:
            return
        if not self.job.done():
            self.info.setText(
                f"Готово {self.progress[0]} из {len(self.sent)}. Формирование в Excel…"
            )
            return
        self.timer.stop()
        job, self.job = self.job, None
        self.pool.shutdown(wait=False)
        self.controls(True)
        try:
            dest = job.result()
        except Exception as exc:
            self.info.setText("Экспорт остановлен. " + str(exc))
            return
        self.info.setText(f"Готово {len(self.sent)} заключений. {dest}")
        self.start.setText("Сформировать ещё раз")
        try:
            show_history(self, dest)
        except Exception as exc:
            self.info.setText(f"Файлы сохранены в {dest}. Ошибка просмотра — {exc}")
            return
        self.accept()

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
    dialog = Dialog(parent, row, [] if isinstance(row, list) else prepare(row))
    manual = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
    if not manual and (dialog.grid is None or None not in dialog.c):
        QTimer.singleShot(0, dialog, dialog.launch)
    elif not manual:
        dialog.info.setText(
            "Есть ошибки в строках. Проверьте список и запустите экспорт доступных стыков."
        )
    dialog.exec()
