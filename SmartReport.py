"""RedUsersLab SMART REPORT 1.5.7.0 · Алексей Ефесов."""
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

from lxml import etree as xml
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, range_boundaries
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout,
    QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)
import DefectCards
import RedUsersLab as arc

CHOICES = ("Годен", "Ремонт", "Не годен")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(u, r):
    require(r in CHOICES, "Выберите решение R.")
    require(u and len(u.encode("utf-16-le")) <= 65534 and
            not re.search(r"^[=+@-]|[\x00-\x08\x0b-\x1f\x7f]|_x[\da-fA-F]{4}_", u),
            "Проверьте текст U. Формулы, служебные символы и пустая строка запрещены.")
    require(not (r == "Годен" and ">" in u), "В U есть знак >. Проверьте решение.")
    require(u.upper() != "ДНО" or r == "Годен", "ДНО противоречит решению R.")


def target(db):
    name = arc.read_setting(db, "excel_path")
    sheet = arc.read_setting(db, "excel_sheet")
    require(name and sheet and Path(name).suffix.lower() == ".xlsx",
            "Импортируйте журнал XLSX в архиве РК.")
    return Path(name).resolve(), sheet


def verify_row(row, count):
    require(row["report_key"] and row["line"] and row["joint"],
            "Не хватает номера заключения, линии или стыка.")
    v = row["exposures"]
    require(v.isdecimal() and int(v) == count and count > 0,
            f"В журнале V = {v or 'пусто'}, в DCM кадров {count}. Сверьте привязку и все экспозиции.")


def read_row(path, sheet, number):
    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
        ws = book[sheet]
        values = next(ws.iter_rows(min_row=number, max_row=number, max_col=32,
                                   values_only=True), None)
        require(values, "Строка не найдена в Excel.")
        return list(values), ws._worksheet_path.lstrip("/")


def patch_file(src, out, member, number, changes):
    with ZipFile(src) as z, ZipFile(out, "w") as dst:
        names = z.namelist()
        require(len(names) == len(set(names)) and
                not any(n.lower().startswith("_xmlsignatures/") for n in names),
                "Книга подписана или содержит повторяющиеся компоненты.")
        dst.comment = z.comment
        root = xml.fromstring(z.read(member), xml.XMLParser(resolve_entities=False, no_network=True))
        require(root.tag == NS+"worksheet" and not root.getroottree().docinfo.doctype
                and root.find(NS+"sheetProtection") is None, "Лист защищён или формат не поддерживается.")
        rows = root.findall(f"{NS}sheetData/{NS}row[@r='{number}']")
        require(len(rows) == 1, "Неоднозначная строка в Excel.")
        line = rows[0]
        for tag in ("mergeCell", "f"):
            for item in root.iter(NS+tag):
                if item.get("ref"):
                    x,y,X,Y = range_boundaries(item.get("ref"))
                    require(not (y <= number <= Y and any(x <= i <= X for i in changes)),
                            "Целевая ячейка входит в объединение или диапазон формулы.")
        for col, value in changes.items():
            ref = get_column_letter(col) + str(number)
            cells = line.findall(f"{NS}c[@r='{ref}']")
            require(len(cells) <= 1, "Дубликат ячейки " + ref)
            if cells:
                cell = cells[0]
                require(all(c.tag in (NS+"v", NS+"is") for c in cell)
                        and cell.get("t") not in ("e","str") and not cell.get("cm"),
                        f"{ref} содержит формулу, ошибку или служебные данные.")
                for c in list(cell):
                    cell.remove(c)
            else:
                cell = xml.Element(NS+"c", r=ref)
                for i, other in enumerate(line):
                    if other.tag != NS+"c" or range_boundaries(other.get("r"))[0] > col:
                        line.insert(i, cell)
                        break
                else:
                    line.append(cell)
            if value is None:
                cell.attrib.pop("t",None)
                continue
            cell.set("t","inlineStr")
            xml.SubElement(xml.SubElement(cell,NS+"is"),NS+"t").text = value
        data = xml.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
        for part in z.infolist():
            dst.writestr(part, data if part.filename == member else z.read(part))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def unlocked(path):
    require(not path.with_name("~$"+path.name).exists(), "Закройте книгу в Excel и повторите.")
    require(os.access(path, os.W_OK), "Нет доступа на запись к журналу.")


def save(db_path, row, dest, count, u, r, recheck, *, undo=None):
    if undo is None:
        validate(u, r)
    verify_row(row, count)
    # Match the canonical path used during import (including Windows 8.3 TEMP aliases).
    path = Path(dest[0]).resolve(strict=True)
    sheet = dest[1]
    n = row["row_number"]
    changes = {i:v for i,v,old in [(18,r,row["result"]), (21,u,row["defects"])] if v != old}
    if undo is not None:
        with closing(arc.database_connect(db_path)) as db:
            prior = previous(db,row,(path,sheet))
        require(prior == undo, "Запись уже изменилась.")
        r,u = prior["old_r"],prior["old_u"]
        changes = {i:v for i,v,old in [(18,r,row["result"]), (21,u,row["defects"])] if v!=old}
        changes = {i:v or None for i,v in changes.items()}
    require(changes, "Нет изменений.")
    unlocked(path)
    original_hash = digest(path)
    vals, member = read_row(path, sheet, n)
    old = arc.convert_excel_row(vals, n, path, sheet)
    require(old and old[0] == row["id"], "В Excel строка уже изменилась. Сверьте журнал и повторите импорт.")
    for i, value in changes.items():
        vals[i-1] = value
    updated = arc.convert_excel_row(vals, n, path, sheet)
    backup = path.parent / "RedUsersLab_Backup" / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_row{n}_" + path.name)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as f:
        tmp = Path(f.name)
    try:
        patch_file(path, tmp, member, n, changes)
        actual, _ = read_row(tmp, sheet, n)
        require(actual == vals, "Проверка записанных значений не прошла.")
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "Ошибка проверки XLSX.")
        with closing(arc.database_connect(db_path)) as db:
            db.execute("BEGIN IMMEDIATE")
            current_path, current_sheet = target(db)
            require(current_path == path and current_path.samefile(path),
                    "Изменился путь к журналу Excel. Повторно откройте SMART REPORT.")
            require(current_sheet == sheet, "Сменился лист журнала Excel.")
            require(recheck() == row, "Сменился стык или привязка DCM. Проверьте выбранную строку.")
            require(db.execute("SELECT COUNT(*) FROM journal WHERE row_number=?", (n,)).fetchone()[0]==1
                    and db.execute("SELECT 1 FROM journal WHERE id=?", (row["id"],)).fetchone(),
                    "Строка отсутствует или неоднозначна.")
            db.execute("INSERT INTO journal VALUES("+",".join("?"*len(updated))+")", updated)
            for table in ("links","match_notes"):
                db.execute(f"UPDATE {table} SET journal_id=? WHERE journal_id=?", (updated[0], row["id"]))
            db.execute("DELETE FROM journal WHERE id=?", (row["id"],))
            db.execute("""CREATE TABLE IF NOT EXISTS smart_report_log(
                saved_at TEXT, book TEXT, sheet TEXT, row_number INTEGER, report TEXT,
                old_r TEXT, new_r TEXT, old_u TEXT, new_u TEXT, backup TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS pro_undo(
                 backup TEXT PRIMARY KEY, new_id TEXT, source_hash TEXT, reverted INTEGER)""")
            db.execute("INSERT INTO pro_undo VALUES(?,?,?,?)",
                       (str(backup),updated[0],original_hash,int(undo is not None)))
            db.execute("INSERT INTO smart_report_log VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (arc.time_now(),str(path),sheet,n,row["report"],row["result"],r,
                        row["defects"],u,str(backup)))
            backup.parent.mkdir(exist_ok=True)
            with path.open("rb") as src, backup.open("xb") as dst:
                import shutil
                shutil.copyfileobj(src,dst)
                dst.flush()
                os.fsync(dst.fileno())
            unlocked(path)
            require(digest(backup)==original_hash==digest(path), "Книга изменилась. Запись отменена.")
            os.replace(tmp,path)
            try:
                db.commit()
            except Exception as exc:
                raise RuntimeError(f"Excel записан, архив не обновлён. Повторите импорт. Копия: {backup}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return backup


def save_interactive(w,row,dest,count,u,r,check,undo=None):
    """Run workbook I/O off the GUI thread. Query the live viewer only on Qt's thread."""
    from concurrent.futures import Future, ThreadPoolExecutor
    from queue import SimpleQueue, Empty
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QProgressBar

    class Busy(QDialog):
        def reject(self):
            pass

        def closeEvent(self,event):
            event.ignore()

    dlg = Busy(w)
    dlg.setWindowTitle("Журнал Excel")
    dlg.setWindowFlag(Qt.WindowCloseButtonHint,False)
    layout = QVBoxLayout(dlg)
    layout.addWidget(QLabel(f"Строка {row['row_number']}  ·  Проверка книги и сохранение…"))
    bar = QProgressBar()
    bar.setRange(0,0)
    layout.addWidget(bar)
    requests = SimpleQueue()
    def recheck():
        ticket = Future()
        requests.put(ticket)
        return ticket.result(timeout=30)
    def poll():
        try:
            ticket = requests.get_nowait()
        except Empty:
            pass
        else:
            try:
                ticket.set_result(check())
            except Exception as err:
                ticket.set_exception(err)
        if job.done():
            timer.stop()
            dlg.accept()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(save,w.archive_db,row,dest,count,u,r,recheck,undo=undo)
        timer = QTimer(dlg)
        timer.timeout.connect(poll)
        timer.start(50)
        dlg.exec()
        dlg.deleteLater()
        return job.result()


def launch(w):
    try:
        row = w.get_current_journal_link()
        with closing(arc.database_connect(w.archive_db)) as db:
            dest = target(db)
        count = len(w.record["frames"])
        n = row["row_number"]
        draft = DefectCards.draft(w.record)
        d = QDialog(w)
        import ProTools
        d.setWindowTitle("Журнал  ·  SMART REPORT PRO")
        d.resize(710,580)
        v = QVBoxLayout(d)
        v.setSpacing(10)
        def label(text):
            t = QLabel()
            t.setTextFormat(Qt.TextFormat.PlainText)
            t.setWordWrap(True)
            t.setText(text)
            v.addWidget(t)
            return t
        label(f"SMART REPORT    /    {row['report']}     ·     {row['line']}     ·     {row['joint']}").setStyleSheet("font-size:18px;color:#61dfca;font-weight:bold")
        label(f"{dest[0]}\nЛист «{dest[1]}»   ·   строка {n}   ·   DCM {count} эксп.   ·   V = {row['exposures']}\n{row['linked_path']}")
        label(ProTools.summary(w.record)+"  ·  Только подтверждённые размеры на общей шкале, без перехода через ноль. Сумма не включается в U автоматически.")
        label(f"Сейчас в архиве    ·    R{n}   {row['result'] or '—'}    /    U{n}")
        before = QPlainTextEdit()
        before.setPlainText(row["defects"])
        before.setReadOnly(True)
        before.setMaximumHeight(90)
        v.addWidget(before)
        h = QHBoxLayout()
        v.addLayout(h)
        h.addWidget(QLabel(f"U{n}   ·   Новая запись целиком"))
        h.addStretch()
        edit = QPlainTextEdit()
        edit.setPlainText(row["defects"])
        edit.setPlaceholderText("Введите дефекты или нажмите «Из карточек»")
        for text, value in [("Из карточек",draft),("ДНО","ДНО")]:
            btn = QPushButton(text)
            h.addWidget(btn)
            btn.setEnabled(bool(value))
            btn.clicked.connect(lambda checked=False,x=value:edit.setPlainText(x))
        add = QPushButton("Дополнить из карточек")
        add.setEnabled(bool(draft))
        def append_cards():
            text = edit.toPlainText().strip()
            if draft in text or text.upper()=="ДНО":
                return w.info_message("Уберите ДНО или проверьте повтор черновика.")
            edit.setPlainText((text+" "+draft).strip())
        add.clicked.connect(append_cards)
        h.addWidget(add)
        v.addWidget(edit)
        h = QHBoxLayout()
        v.addLayout(h)
        h.addWidget(QLabel(f"R{n}   ·   Решение специалиста"))
        result = QComboBox()
        result.addItems(["Выберите решение",*CHOICES])
        h.addWidget(result,1)
        status = label("")
        status.setStyleSheet("color:#ffd089")
        hist = QPushButton("История этой строки · отменить запись")
        v.addWidget(hist)
        def open_log():
            if history(w):
                d.reject()
        hist.clicked.connect(open_log)
        tick = QCheckBox("Сверил стык, все экспозиции, полный текст U и решение R")
        v.addWidget(tick)
        go = QPushButton("Проверить изменения →")
        go.setObjectName("primary")
        v.addWidget(go)
        def refresh(*args):
            tick.setChecked(False)
            try:
                verify_row(row,count)
                u,r = edit.toPlainText().strip(),result.currentText()
                validate(u,r)
                require((u,r)!=(row["defects"],row["result"]), "Нет изменений.")
                status.setText("Будет создана копия исходной книги в папке RedUsersLab_Backup.")
                tick.setEnabled(True)
            except ValueError as exc:
                status.setText(str(exc))
                tick.setEnabled(False)
        tick.toggled.connect(go.setEnabled)
        go.setEnabled(False)
        edit.textChanged.connect(refresh)
        result.currentTextChanged.connect(refresh)
        refresh()
        def submit():
            u,r = edit.toPlainText().strip(),result.currentText()
            m = QMessageBox(d)
            m.setWindowTitle("Подтверждение записи в исходный журнал")
            m.setTextFormat(Qt.TextFormat.PlainText)
            m.setText(f"{dest[0].name}  /  {dest[1]}  /  {row['report']}  /  {row['line']}  /  {row['joint']}\n\n"
                      f"R{n}     {row['result'] or '—'}  →  {r}\n\nU{n} было\n{row['defects'] or '—'}\n\nU{n} станет\n{u}")
            yes = m.addButton("Записать в Excel",QMessageBox.ButtonRole.AcceptRole)
            cancel = m.addButton("Назад",QMessageBox.ButtonRole.RejectRole)
            m.setDefaultButton(cancel)
            m.exec()
            if m.clickedButton()!=yes:
                return
            try:
                def check():
                    current = w.get_current_journal_link()
                    require(len(w.record["frames"])==count and DefectCards.draft(w.record)==draft,
                            "Изменились карточки или кадры. Откройте окно заново.")
                    return current
                go.setEnabled(False)
                path = save_interactive(w,row,dest,count,u,r,check)
            except Exception as exc:
                refresh()
                w.error("Закройте книгу в Excel и проверьте доступ. "+str(exc) if isinstance(exc,PermissionError) else str(exc))
                return
            d.accept()
            w.info_message(f"Журнал и архив обновлены. Строка {n}.\nКопия до записи: {path}")
        go.clicked.connect(submit)
        d.exec()
        d.deleteLater()
    except Exception as exc:
        w.error(str(exc))


def entries(db, row, dest):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='smart_report_log'").fetchone():
        return []
    return [dict(x) for x in db.execute(
        """SELECT * FROM smart_report_log WHERE book=? AND sheet=? AND row_number=? AND report=?
           ORDER BY rowid DESC LIMIT 50""", (str(dest[0]), dest[1], row["row_number"], row["report"]))]


def previous(db, row, dest, *, preview=False):
    logs = entries(db,row,dest)
    require(logs, "История пуста.")
    last = logs[0]
    require(db.execute("SELECT 1 FROM sqlite_master WHERE name='pro_undo'").fetchone(),
            "Для старой версии доступен только просмотр.")
    token = db.execute("SELECT * FROM pro_undo WHERE backup=?", (last["backup"],)).fetchone()
    require(token and not token["reverted"] and token["new_id"] == row["id"],
            "Для этой версии строки отмена недоступна.")
    src = Path(last["backup"])
    require(src.is_file() and digest(src)==token["source_hash"],"Нет проверенной резервной копии.")
    if preview:
        return last
    values, _ = read_row(src, dest[1], row["row_number"])
    for col, field in [(18,"old_r"),(21,"old_u")]:
        value = values[col-1]
        require(value is None or isinstance(value,str), "В исходной ячейке не текст.")
        require((value or "")==last[field],"Текст резервной копии отличается от истории.")
    values[17],values[20] = last["new_r"],last["new_u"]
    check = arc.convert_excel_row(values,row["row_number"],dest[0],dest[1])
    require(check and check[0]==row["id"], "Изменились данные строки.")
    return last


def history(w):
    try:
        row = w.get_current_journal_link()
        count = len(w.record["frames"])
        with closing(arc.database_connect(w.archive_db)) as db:
            dest = target(db)
            logs = entries(db,row,dest)
            if not logs:
                w.info_message("Записей для этой строки пока нет.")
                return False
            try:
                last = previous(db,row,dest,preview=True)
                reason = "Отменить последнюю запись R и U"
            except (ValueError,OSError) as exc:
                last,reason = None,str(exc)
        d = QDialog(w)
        d.setWindowTitle(f"История · {row['report']} · {row['line']} · {row['joint']}")
        d.resize(710,460)
        layout = QVBoxLayout(d)
        log = QPlainTextEdit()
        log.setReadOnly(True)
        log.setPlainText("\n\n".join(
            f"{x['saved_at']}   ·   {x['sheet']}   ·   строка {x['row_number']}\n"
            f"R   {x['old_r']} → {x['new_r']}\nU было   {x['old_u']}\nU стало   {x['new_u']}\n"
            f"Копия   {x['backup']}" for x in logs))
        layout.addWidget(log)
        button = QPushButton(reason)
        button.setEnabled(last is not None)
        button.clicked.connect(d.accept)
        layout.addWidget(button)
        close = QPushButton("Закрыть")
        close.clicked.connect(d.reject)
        layout.addWidget(close)
        ok = d.exec()
        d.deleteLater()
        if not ok or not last:
            return False
        m = QMessageBox(w)
        m.setWindowTitle("Подтверждение отмены")
        m.setTextFormat(Qt.TextFormat.PlainText)
        m.setText(f"{dest[0]}\n{dest[1]} · {row['report']} · строка {row['row_number']}\n"
                  f"Вернуть R — {last['old_r']}\nВернуть U — {last['old_u']}\n"
                  "Будет создана новая резервная копия. Карточки останутся без изменений.")
        m.setStandardButtons(QMessageBox.Yes|QMessageBox.No)
        m.setDefaultButton(QMessageBox.No)
        if m.exec()!=QMessageBox.Yes:
            return False
        backup = save_interactive(w,row,dest,count,None,None,w.get_current_journal_link,undo=last)
        w.info_message(f"Отмена записана в Excel и архив. Копия до отмены — {backup}")
        return True
    except Exception as exc:
        w.error(str(exc))
        return False
