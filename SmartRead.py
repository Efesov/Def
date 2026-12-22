"""RedUsersLab 1.5.5.9. Offline marking and ruler suggestions in source coordinates."""

import re, os, shutil, subprocess, math
from pathlib import Path
import cv2 as cv
import numpy as np


def engine():
    for d in ("ProgramFiles", "LOCALAPPDATA"):
        p = (
            Path(os.environ.get(d, "/"))
            / ("Programs" if d == "LOCALAPPDATA" else "")
            / "Tesseract-OCR"
            / "tesseract.exe"
        )
        if p.is_absolute() and p.is_file():
            return str(p)
    return shutil.which("tesseract")


def read(img, exe, digits=False):
    a = cv.copyMakeBorder(img, 12, 12, 12, 12, cv.BORDER_CONSTANT, value=255)
    args = [exe, "stdin", "stdout", "-l", "eng", "--psm", "7"]
    if digits:
        args += ["-c", "tessedit_char_whitelist=0123456789"]
    r = subprocess.run(
        args,
        input=cv.imencode(".png", a)[1].tobytes(),
        capture_output=True,
        timeout=6,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode:
        raise ValueError("OCR: " + r.stderr.decode(errors="replace")[:200])
    return r.stdout.decode(errors="replace").strip().upper()


def fields(text):
    s = re.sub(r"\s+", " ", text.upper())
    s = re.sub(r"(?<=-)[0-9O]{4}(?=-)", lambda m: m[0].replace("O", "0"), s)
    n = set(
        re.findall(
            r"T\s*P\s*[I1L]\s*[-_ ]?\s*P\s*K\s*[-_ ]?\s*((?:\d\s*){4,7})(?!\d)", s
        )
    )
    n = {re.sub(r"\s", "", v) for v in n}
    m = re.search(
        r"(?<!\d)(\d{2,5}\s*-\s*\d{3,5}\s*-\s*[A-Z][A-Z0-9]{0,6})\s+([SFJL]\s*\d{1,4}(?:RW|R)?)\b",
        s,
    )
    return (
        [
            next(iter(n)) if len(n) == 1 else "",
            *(v.replace(" ", "") for v in m.groups()),
        ]
        if m
        else [next(iter(n)) if len(n) == 1 else "", "", ""]
    )


def regions(a, roi=None):
    if roi:
        return [tuple(map(int, roi))]
    m = cv.subtract(a, cv.blur(a, (31, 31)))
    boxes = cv.connectedComponentsWithStats(
        cv.dilate((m > 47).astype("uint8"), np.ones((3, 27), np.uint8))
    )[2][1:]
    return [
        (max(0, x - 3), max(0, y - 3), x + w + 3, y + h + 3)
        for x, y, w, h, n in sorted(boxes, key=lambda z: -int(z[2]))
        if 10 <= h <= 65 and w > 145 and w > 5 * h
    ][:6]


def marking(a, exe, roi=None):
    lines = []
    for l, t, r, b in regions(a, roi):
        img = a[t:b, l:r]
        if img.size < 10:
            continue
        hi = cv.subtract(img, cv.blur(img, (25, 25)))
        plain = 255 - np.clip((hi.astype(float) - 20) * 3.5, 0, 255).astype("uint8")
        for view in (plain[::-1], plain, plain[::-1, ::-1], plain[:, ::-1]):
            txt = read(
                cv.resize(view, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC), exe
            )
            if any(fields(txt)):
                lines.append(txt)
                break
        if all(fields(" | ".join(lines))):
            break
    return lines


def ticks(a):
    high = cv.subtract(a, cv.blur(a, (31, 31)))
    boxes = cv.connectedComponentsWithStats((high > 47).astype("uint8"))[2][1:]
    bars = sorted(
        (int(x + w // 2), int(y + h // 2), int(h))
        for x, y, w, h, n in boxes
        if 38 <= h <= 145 and 0.1 < w / h < 0.38 and n > h * w * 0.28
    )
    best = []
    for i, p in enumerate(bars[:100]):
        for q in bars[i + 1 : 100]:
            dx = q[0] - p[0]
            dy = q[1] - p[1]
            if not 1.7 * p[2] < dx < 14 * p[2] or abs(dy) > 0.38 * dx:
                continue
            seq = [p, q]
            for z in bars[i + 1 : 100]:
                if (
                    abs(z[0] - seq[-1][0] - dx) < 0.09 * dx
                    and abs(z[1] - seq[-1][1] - dy) < 0.34 * p[2]
                    and abs(z[2] - p[2]) < 0.3 * p[2]
                ):
                    seq.append(z)
            if len(seq) > len(best) and len(seq) >= 3 and abs(p[2] - q[2]) < 0.3 * p[2]:
                best = seq
    return best


def coordinate(pt, p, q, u, v):
    d = np.subtract(q, p).astype(float)
    norm = float(d @ d)
    if norm < 1 or u == v or not np.isfinite([*pt, *p, *q, u, v]).all():
        raise ValueError("Проверьте две разные точки и значения.")
    return float(u + (np.subtract(pt, p) @ d) * (v - u) / norm), abs(v - u) / math.sqrt(
        norm
    )


def numbered(a, bars, exe):
    m = cv.subtract(a, cv.blur(a, (31, 31)))
    hits = []
    for i, (x, y, h) in enumerate(bars[:12]):
        b = m[max(0, y - 59) : y + 54, max(0, x - 214) : max(0, x - 20)]
        if b.size and np.count_nonzero(b > 48) > 350:
            s = read(np.where(b[::-1, ::-1] > 48, 0, 255).astype("uint8"), exe, True)
            if s.isdigit() and len(s) <= 3 and str(int(s)) == s:
                hits.append((i, int(s) * 10))
    if len(hits) < 2:
        return []
    i, u = hits[0]
    j, v = hits[-1]
    if abs(v - u) != 50 * (j - i) or any(
        (n - u) * (j - i) != (l - i) * (v - u) for l, n in hits
    ):
        return []
    return [(list(bars[k][:2]), n) for k, n in (hits[0], hits[-1])]


def analyse(raw, photo, roi):
    import GVTools as gv

    a = gv.smart_overview(raw, photo)
    bars = ticks(a)
    exe = engine()
    error = ""
    lines = []
    anchors = []
    try:
        if exe:
            lines = marking(a, exe, roi)
            anchors = numbered(a, bars, exe)
        else:
            error = "Для OCR установите Tesseract OCR с eng. Ручной ввод доступен."
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        error = str(e)
    return a, bars, anchors, lines, error


from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QImage
from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QButtonGroup,
    QMessageBox,
    QCheckBox,
)


class Canvas(QWidget):
    def __init__(self, d):
        super().__init__(d)
        self.d = d
        self.setMinimumSize(580, 250)
        self.img = None

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#05090e"))
        if self.img is None:
            return
        self.s = min(self.width() / self.img.width(), self.height() / self.img.height())
        self.off = QPointF(
            (self.width() - self.img.width() * self.s) / 2,
            (self.height() - self.img.height() * self.s) / 2,
        )
        p.translate(self.off)
        p.scale(self.s, self.s)
        p.drawImage(0, 0, self.img)
        p.scale(1 / self.s, 1 / self.s)
        for x, y, h in self.d.bars:
            p.setPen(QPen(QColor("#ffbc4c"), 1))
            p.drawEllipse(QPointF(x * self.s, y * self.s), 9, 9)
        for i, pt in enumerate(self.d.pts):
            if pt is None:
                continue
            q = QPointF(*pt) * self.s
            p.setPen(QPen(QColor("#4df5db" if i < 2 else "#ff89aa"), 2))
            p.drawEllipse(q, 5, 5)
            p.drawText(q + QPointF(8, -10), "ABP"[i])

    def mousePressEvent(self, e):
        if self.img is None or not hasattr(self, "off"):
            return
        p = (e.position() - self.off) / self.s
        if not (0 <= p.x() < self.img.width() and 0 <= p.y() < self.img.height()):
            return
        i = self.d.group.checkedId()
        self.d.pts[i] = [round(p.x(), 2), round(p.y(), 2)]
        self.d.group.button(min(2, i + 1)).setChecked(True)
        self.d.change()
        self.update()


class Dialog(QDialog):
    def __init__(self, w, roi=None):
        super().__init__(w)
        self.w = w
        self.idx = w.index
        self.raw = w.raw
        self.fr = w.current_record()
        self.setWindowTitle(
            "SMART READ   /   SMART RULER   ·   "
            + w.path.name
            + "   № "
            + str(w.index + 1)
        )
        self.resize(1140, 770)
        lay = QVBoxLayout(self)
        self.pts = [None, None, None]
        self.bars = []

        def lab(s):
            a = QLabel(s)
            a.setTextFormat(Qt.PlainText)
            a.setWordWrap(True)
            lay.addWidget(a)
            return a

        def row():
            r = QHBoxLayout()
            lay.addLayout(r)
            return r

        lab(
            "SMART READ    /    Наборка   •   "
            + ("выделенная ROI" if roi else "весь кадр")
            + "   •   исходная ориентация"
        )
        self.text = lab("Анализ кадра…")
        r = row()
        self.fields = []
        for name in ["№ TPI-PK", "Линия", "Стык"]:
            r.addWidget(QLabel(name))
            b = QLineEdit()
            r.addWidget(b)
            self.fields.append(b)
        check = QPushButton("Сверить с журналом")
        r.addWidget(check)
        check.clicked.connect(self.lookup)
        self.status = lab("Связь архива не меняется.")
        self.canvas = Canvas(self)
        lay.addWidget(self.canvas, 1)
        lab(
            "SMART RULER    /    Жёлтые круги — возможные риски. Укажите A и B на мернике, введите их координаты в мм и щёлкните точку P. Проверьте направление и единицы."
        )
        r = row()
        self.group = QButtonGroup(self)
        self.val = []
        for i, name in enumerate(["A, мм", "B, мм", "Точка P"]):
            b = QPushButton(name)
            b.setCheckable(True)
            self.group.addButton(b, i)
            r.addWidget(b)
            if i < 2:
                q = QLineEdit()
                q.textChanged.connect(self.change)
                r.addWidget(q)
                self.val.append(q)
        self.group.button(0).setChecked(True)
        self.result = lab(
            "Проекция на прямую AB. Для криволинейных швов используйте локальный участок."
        )
        self.confirm = QCheckBox(
            "Проверил риски, направление, плоскость мерника и значения в мм"
        )
        lay.addWidget(self.confirm)
        r = row()
        self.save = QPushButton("Сохранить поля и подтверждённый мерник")
        self.save.clicked.connect(lambda: self.store(False))
        r.addWidget(self.save)
        self.setscale = QPushButton("Сохранить и изменить масштаб")
        self.setscale.clicked.connect(lambda: self.store(True))
        r.addWidget(self.setscale)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        r.addWidget(close)
        self.save.setEnabled(False)
        self.setscale.setEnabled(False)
        self.job = w.background_pool.submit(
            analyse, w.raw, w.frames[w.index]["photo"], roi
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(120)

    def poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        try:
            a, self.bars, anchors, lines, error = self.job.result()
            self.canvas.img = QImage(
                a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_Grayscale8
            ).copy()
            self.text.setText(
                ("  /  ".join(lines) or "Наборка не распознана. Попробуйте ROI.")
                + "  "
                + error
                + ("   •   Гипотеза мерника в см × 10" if anchors else "")
            )
            old = self.fr.get("smart_read", {})
            for q, v in zip(self.fields, old.get("fields", fields(" | ".join(lines)))):
                q.setText(v)
            if old.get("points"):
                self.pts = old["points"].copy()
                for q, v in zip(self.val, old["mm"]):
                    q.setText(str(v))
            elif anchors:
                for i, (pt, n) in enumerate(anchors):
                    self.pts[i] = pt
                    self.val[i].setText(str(n))
            if self.pts[1]:
                self.group.button(2).setChecked(True)
            self.canvas.update()
            self.change()
            self.lookup()
            self.save.setEnabled(True)
            self.setscale.setEnabled(True)
        except Exception as e:
            self.text.setText(str(e))

    def lookup(self):
        import RedUsersLab as arc
        from contextlib import closing

        num, line, joint = [x.text().strip().upper() for x in self.fields]
        if not re.fullmatch("[0-9]{4,7}", num):
            self.status.setText("Проверьте номер заключения.")
            return
        try:
            with closing(arc.database_connect(self.w.archive_db)) as db:
                rows = db.execute(
                    "SELECT line,joint FROM journal WHERE report_key=? LIMIT 2",
                    ("TPI-PK-" + num,),
                ).fetchall()
            if len(rows) != 1:
                self.status.setText(
                    "Нет строки журнала"
                    if not rows
                    else "Несколько строк. Сверьте вручную."
                )
                return
            a, b = [str(v or "").strip().upper() for v in rows[0]]
            self.status.setText(
                f"Журнал   {a}   /   {b}    •    "
                + (
                    "Три поля совпали"
                    if line and joint and (line, joint) == (a, b)
                    else "Требуется сверка"
                )
            )
        except Exception as e:
            self.status.setText(str(e))

    def calc(self):
        u, v = [float(x.text().replace(",", ".")) for x in self.val]
        a, b, p = self.pts
        if not a or not b:
            raise ValueError("Укажите A и B.")
        x, s = coordinate(p or a, a, b, u, v)
        if not 1e-8 <= s <= 100:
            raise ValueError("Проверьте масштаб.")
        return u, v, x, s

    def change(self):
        if not hasattr(self, "confirm"):
            return
        self.confirm.setChecked(False)
        try:
            u, v, x, s = self.calc()
            self.result.setText(
                f"{s:.6f} мм/пиксель   •   "
                + (
                    f"P ≈ {x:.2f} мм"
                    + ("   Вне отрезка AB" if not min(u, v) <= x <= max(u, v) else "")
                    if self.pts[2]
                    else "Укажите точку P"
                )
            )
        except ValueError:
            self.result.setText("Нужны две разные отметки и обе координаты в мм.")

    def store(self, scale=False):
        if self.w.current_record() is not self.fr or self.raw is not self.w.raw:
            return self.reject()
        data = dict(fields=[q.text().strip() for q in self.fields])
        if scale or self.confirm.isChecked():
            if not self.confirm.isChecked():
                return self.result.setText("Сначала подтвердите риски и значения.")
            try:
                u, v, x, s = self.calc()
            except ValueError as e:
                return self.result.setText(str(e))
            data.update(
                points=self.pts, mm=[u, v], position=x if self.pts[2] else None, scale=s
            )
            if scale:
                self.w.scale.setValue(s)
        self.fr.setdefault("smart_read", {}).update(data)
        if self.w.save_record():
            self.accept()


def launch(w, roi=False):
    if w.raw is None:
        return w.info_message("Откройте экспозицию.")
    box = w.current_record().get("roi") if roi else None
    if roi and not box:
        return w.info_message("Сначала обведите наборку инструментом ROI.")
    d = Dialog(w, box)
    d.exec()
    d.timer.stop()
    d.job.cancel()
    d.deleteLater()
