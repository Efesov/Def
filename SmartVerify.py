"""RedUsersLab • SMART VERIFY. Local exploratory matching, no edits to source data."""

from pathlib import Path
import os, hashlib, sqlite3, io, threading, itertools, csv
from collections import defaultdict, Counter
from functools import lru_cache
from contextlib import closing
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
import DefectVision as dv


class Stopped(Exception):
    pass


def check(stop):
    if stop.is_set():
        raise Stopped


def blur(a, x, y):
    return cv.GaussianBlur(a, (0, 0), x, sigmaY=y)


def prepare(raw):
    """Fixed preview coordinate system. Original GV values remain untouched."""
    a = cv.resize(-raw[::-1].astype("f"), (1268, 500), interpolation=cv.INTER_AREA)
    lo, hi = np.percentile(a[::3, ::3], [0.6, 99.4])
    view = np.clip((a - lo) * (255 / max(hi - lo, 1e-8)), 0, 255).astype("B")
    reason = ""
    if raw.shape[1] < raw.shape[0] * 1.6 or (np.median(view, axis=0) > 25).mean() < 0.5:
        reason = "Узкий объект или неподходящая геометрия"
    y = (blur(a, 18, 6) - blur(a, 18, 29))[75:395].argmax(0) + 75
    x = np.linspace(-1, 1, len(y))
    keep = np.ones(len(x), bool)
    curve = np.full(len(y), 250, "f")
    for threshold in (65, 35, 18, 13, 10):
        if keep.sum() < 100:
            break
        curve = np.polyval(np.polyfit(x[keep], y[keep], 2), x).astype("f")
        keep = abs(curve - y) < threshold
    if not reason and (
        keep.mean() < 0.55 or curve.min() < 40 or curve.max() > 458 or hi <= lo
    ):
        reason = "Ось шва ненадёжна"
    Y, X = np.indices((100, 1268), dtype="f")
    t = cv.remap(a, X, Y + curve - 50, cv.INTER_LINEAR)

    def norm(q):
        q = q / (np.sqrt(blur(q * q, 18, 9)) + 0.16 * np.std(q) + 0.0001)
        return np.clip(np.rint(q[30:70, 50:-50] * 32), -127, 127).astype("b")

    m = norm(blur(t, 1.8, 1.2) - blur(t, 22, 1.2))
    f = norm(blur(t, 0.78, 0.78) - blur(t, 3.8, 0.78))
    if not reason and (m.std() < 6 or f.std() < 4):
        reason = "Недостаточно деталей"
    return view, curve, m, f, reason


def descriptor(m):
    # Shift-tolerant shortlist, never used for the final verdict.
    q = cv.resize(m.astype("f"), (192, 4), interpolation=cv.INTER_AREA)
    d = np.log1p(abs(np.fft.rfft(q, axis=1)[:, 2:50])).flatten()
    d -= d.mean()
    return (d / (np.linalg.norm(d) + 1e-6)).astype("f")


def match(A, B):
    a, f = A
    b, g = B
    best = (0, False, [])
    for flip in (False, True):
        if flip:
            b, g = b[:, ::-1], g[:, ::-1]
        hits = []
        for x in (80, 332, 584, 836):
            tile = a[11:29, x : x + 240]
            if tile.std() < 5:
                continue
            _, v, _, (u, t) = cv.minMaxLoc(
                cv.matchTemplate(b, tile, cv.TM_CCORR_NORMED)
            )
            if v < 0.80:
                continue
            left = max(0, u - 4)
            _, w, _, _ = cv.minMaxLoc(
                cv.matchTemplate(
                    g[max(0, t - 3) : t + 21, left : u + 244],
                    f[11:29, x : x + 240],
                    cv.TM_CCORR_NORMED,
                )
            )
            if w >= 0.35:
                hits.append((x, u, t, float(v), float(w)))
        for p in hits:
            aligned = [q for q in hits if abs(q[1] - q[0] - p[1] + p[0]) <= 16]
            score = sum(min(q[3], q[4]) for q in aligned)
            if (len(aligned), score) > (len(best[2]), best[0]):
                best = score, flip, aligned
    return best


def analyze(A, B, get, stop):
    # A and B contain (cache key, exposure number, pixel digest, exclusion, descriptor).
    choices = {}
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            check(stop)
            same = a[2] == b[2]
            if same:
                score, flip, hits = 100, False, []
            elif a[3] or b[3]:
                continue
            else:
                score, flip, hits = match(get(a), get(b))
            if same or len(hits) >= 2:
                choices[i, j] = (score, flip, hits, same)
    selected = []
    if choices:
        weights = np.zeros((len(A), len(B)))
        for (i, j), (s, *_) in choices.items():
            weights[i, j] = 10 + s
        for ij in zip(*linear_sum_assignment(weights, maximize=True)):
            if ij in choices:
                i, j = ij
                _, flip, hits, same = choices[ij]
                selected.append((A[i][1], B[j][1], flip, hits, same))
    n = len(selected)
    total = min(len(A), len(B))
    valid = min(sum(not a[3] for a in S) for S in (A, B))
    if any(r[-1] for r in selected):
        verdict = "Совпадают пиксели"
    elif n >= 3 and n >= 0.75 * total:
        verdict = "Вероятен повтор"
    elif n:
        verdict = "Проверить вручную"
    elif valid < total or any(a[3] for a in A + B):
        verdict = "Недостаточно данных"
    else:
        verdict = "Совпадений не найдено"
    return verdict, selected


def index_file(db, path, stop, fresh=False):
    stamp = dv.file_stamp(path)
    key = hashlib.sha256(repr((path, stamp)).encode()).hexdigest()
    rows = db.execute(
        "SELECT n,digest,reason,vec FROM frame WHERE k=? ORDER BY n", (key,)
    ).fetchall()
    if rows and not fresh:
        return [(key, n, h, r, np.frombuffer(d, "f")) for n, h, r, d in rows], stamp
    frames = dv.build_index(path, [])
    if not frames:
        raise ValueError("Нет экспозиций")
    result = []
    with db:
        db.execute("DELETE FROM frame WHERE path=?", (path,))
        for n, fr in enumerate(frames, 1):
            check(stop)
            raw = dv.read_checked_frame(path, stamp, fr)
            h = hashlib.sha256(repr((raw.shape, raw.dtype.str)).encode())
            h.update(raw)
            _, _, m, f, reason = prepare(raw)
            d = descriptor(m)
            result.append((key, n, h.hexdigest(), reason, d))
            db.execute(
                "INSERT INTO frame VALUES(?,?,?,?,?,?,?)",
                (
                    key,
                    n,
                    path,
                    h.hexdigest(),
                    reason,
                    d.tobytes(),
                    m.tobytes() + f.tobytes(),
                ),
            )
        dv.verify_source(path, stamp)
    return result, stamp


def shortlist(series, stop):
    # Exact pixel duplicates bypass nearest-neighbour filtering.
    owners = defaultdict(set)
    vectors = []
    ids = []
    for p, frames in series.items():
        for a in frames:
            owners[a[2]].add(p)
            if not a[3]:
                vectors.append(a[4])
                ids.append(p)
    pairs = set()
    for group in owners.values():
        if len(group) > 1:
            root, *rest = sorted(group)
            pairs.update((root, p) for p in rest)
    if not vectors:
        return sorted(pairs)
    V = np.array(vectors, "f")
    V -= V.mean(axis=0)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-6
    votes = defaultdict(Counter)
    for start in range(0, len(V), 64):
        check(stop)
        sim = cv.gemm(V[start : start + 64], V, 1, None, 0, flags=cv.GEMM_2_T)
        for i, row in enumerate(sim):
            p = ids[start + i]
            k = min(24, len(row))
            for j in np.argpartition(-row, k - 1)[:k]:
                if p != ids[j]:
                    votes[p][ids[j]] += max(0.001, float(row[j])) ** 3
    for p, rank in votes.items():
        for q, _ in rank.most_common(5):
            pairs.add(tuple(sorted((p, q))))
    # Include neighbours of neighbours supported by at least two other series.
    # This only expands the shortlist, never infers a match by transitivity.
    graph = defaultdict(set)
    for p, q in pairs:
        graph[p].add(q)
        graph[q].add(p)
    for p in sorted(graph):
        check(stop)
        common = Counter()
        for q in sorted(graph[p]):
            if len(graph[q]) <= 64:
                common.update(sorted(graph[q]))
        for r in graph[p] | {p}:
            common.pop(r, None)
        for q, n in common.most_common(5):
            if n >= 2:
                pairs.add(tuple(sorted((p, q))))
    return sorted(pairs)


def search(paths, cache, stop, notify, manual=False, exhaustive=False):
    paths = list(
        dict.fromkeys(
            os.path.normcase(os.path.abspath(p))
            for p in paths
            if str(p).lower().endswith(".dcm")
        )
    )
    if len(paths) < 2 or (manual and len(paths) != 2):
        raise ValueError("Нужны два разных DCM")
    if manual and os.path.samefile(*paths):
        raise ValueError("Один и тот же файл")
    with closing(sqlite3.connect(cache, timeout=10)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS frame(k TEXT,n INTEGER,path TEXT,digest TEXT,reason TEXT,vec BLOB,data BLOB,PRIMARY KEY(k,n))"
        )
        db.execute("CREATE INDEX IF NOT EXISTS by_path ON frame(path)")

        @lru_cache(maxsize=96)
        def fetch(key, n):
            data = db.execute(
                "SELECT data FROM frame WHERE k=? AND n=?", (key, n)
            ).fetchone()[0]
            return np.frombuffer(data, "b").reshape(2, 40, 1168).astype("f")

        series = {}
        stamps = {}
        skipped = 0
        for i, path in enumerate(paths, 1):
            check(stop)
            notify("progress", f"Индекс DCM  {i} / {len(paths)}")
            try:
                series[path], stamps[path] = index_file(db, path, stop, manual)
            except (Stopped, sqlite3.Error):
                raise
            except Exception as e:
                if manual:
                    raise
                notify("issue", f"{path} — {e}")
                continue
            for a in series[path]:
                if a[3]:
                    skipped += 1
                    notify("issue", f"{path}  #{a[1]} — {a[3]}")
        total = len(series) * (len(series) - 1) // 2
        fast = len(series) > 32 and not exhaustive
        notify("progress", "Отбор похожих серий…")
        pairs = shortlist(series, stop) if fast else itertools.combinations(series, 2)
        size = len(pairs) if fast else total
        found = 0
        for i, (p, q) in enumerate(pairs, 1):
            check(stop)
            notify(
                "progress", f"Сравнение  {i} / {size}   ·   Всего возможных пар {total}"
            )
            verdict, selected = analyze(
                series[p], series[q], lambda a: fetch(a[0], a[1]), stop
            )
            if selected or manual:
                found += 1
                notify(
                    "pair",
                    (
                        p,
                        q,
                        stamps[p],
                        stamps[q],
                        verdict,
                        selected,
                        len(series[p]),
                        len(series[q]),
                    ),
                )
        fetch.cache_clear()
        return (
            f"DCM {len(series)}/{len(paths)}  ·  Пар проверено {size}/{total}  ·  "
            f"С совпадениями {found if not manual else int(bool(selected))}  ·  Исключено кадров {skipped}"
        )


from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QImage, QColor
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QTreeWidget,
    QTreeWidgetItem,
    QFileDialog,
    QComboBox,
    QCheckBox,
    QPlainTextEdit,
    QSplitter,
    QWidget,
    QScrollArea,
    QMessageBox,
)
import queue


def preview(path, stamp, n):
    dv.verify_source(path, stamp)
    fr = dv.build_index(path, [])[n - 1]
    return prepare(dv.read_checked_frame(path, stamp, fr))


def pix(a):
    a = np.ascontiguousarray(a)
    return QPixmap.fromImage(
        QImage(
            a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_RGB888
        ).copy()
    )


COLORS = [(64, 244, 208), (255, 191, 67), (116, 183, 255), (255, 130, 178)]


def paint(data, side, flip, hits, mark):
    v, curve, m, _, _ = data
    v = cv.cvtColor(v, cv.COLOR_GRAY2RGB)
    strips = []
    for n, (x, u, t, _, _) in enumerate(hits):
        col = COLORS[n]
        start = x if not side else (1168 - u - 240 if flip else u)
        y = 11 if not side else t
        line = np.arange(start + 50, start + 290)
        center = curve[line] + y - 11
        if mark:
            upper = np.column_stack([line, center - 16])
            lower = np.column_stack([line, center + 16])
            cv.polylines(v, [np.vstack([upper, lower[::-1]]).astype("i")], True, col, 2)
            cv.putText(
                v,
                str(n + 1),
                (int(line[0]), int(center[0]) - 24),
                cv.FONT_HERSHEY_SIMPLEX,
                0.9,
                col,
                2,
            )
        band = m[y : y + 18, start : start + 240]
        if side and flip:
            band = band[:, ::-1]
        q = np.clip(band.astype("f") * 1.6 + 128, 0, 255).astype("B")
        q = cv.cvtColor(q, cv.COLOR_GRAY2RGB)
        strips.append(cv.copyMakeBorder(q, 1, 1, 2, 2, cv.BORDER_CONSTANT, value=col))
    return v, strips


class VerifyDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("RedUsersLab   /   SMART VERIFY   ·   Сравнение швов")
        self.resize(1240, 805)
        self.cache = str(Path(parent.db_path).with_name("verify_1563_v1.sqlite"))
        self.paths = [
            r[0]
            for r in parent.db.execute(
                "SELECT path FROM files WHERE lower(path) LIKE '%.dcm' ORDER BY path"
            )
        ]
        self.picked = [
            parent.rows[i]["path" if parent.mode.currentIndex() else "linked_path"]
            for i in parent.picked_indices()
        ]
        self.records = []
        self.thread = None
        self.data = None
        self.mail = queue.Queue()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        layout = QVBoxLayout(self)
        title = QLabel("SMART VERIFY     /     Поиск повторных съёмок")
        title.setStyleSheet("font-size:19px;color:#53d9c4;font-weight:bold")
        layout.addWidget(title)
        row = QHBoxLayout()
        layout.addLayout(row)

        def button(text, slot):
            w = QPushButton(text)
            w.clicked.connect(slot)
            row.addWidget(w)
            return w

        self.scan = button(
            f"Весь архив · {len(self.paths)} DCM", lambda: self.start(self.paths)
        )
        self.all = QCheckBox("Все пары")
        self.all.setToolTip(
            "Без галочки для архивов больше 32 файлов действует предварительный отбор. Возможны пропуски."
        )
        row.addWidget(self.all)
        self.two = button("Сравнить выделенные", lambda: self.start(self.picked, True))
        self.enabled_pair = len(self.picked) == 2 and all(self.picked)
        self.two.setEnabled(self.enabled_pair)
        self.files = button("Выбрать два DCM", self.pick)
        self.abort = button("Стоп", self.cancel)
        self.abort.setEnabled(False)
        self.export = button("CSV", self.save)
        self.export.setEnabled(False)
        self.status = QLabel(
            "Выделите две связанные строки в архиве через Ctrl или выберите два файла. Для больших архивов быстрый поиск может пропускать пары."
        )
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        self.table = QTreeWidget()
        self.table.setHeaderLabels(["DCM А", "DCM Б", "Кадры", "Вывод"])
        self.table.setRootIsDecorated(False)
        for i, width in enumerate([116, 116, 76, 185]):
            self.table.setColumnWidth(i, width)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(2, Qt.DescendingOrder)
        self.table.currentItemChanged.connect(self.choose)
        split.addWidget(self.table)
        pane = QWidget()
        right = QVBoxLayout(pane)
        split.addWidget(pane)
        split.setSizes([460, 760])
        split.splitterMoved.connect(lambda *_: self.draw())
        self.verdict = QLabel()
        self.verdict.setStyleSheet("color:#5ce1c4;font-weight:bold;font-size:16px")
        right.addWidget(self.verdict)
        controls = QHBoxLayout()
        right.addLayout(controls)
        self.frames = QComboBox()
        self.frames.currentIndexChanged.connect(self.load)
        controls.addWidget(self.frames, 1)
        self.mark = QCheckBox("Рамки")
        self.mark.setChecked(True)
        self.zoom = QCheckBox("Крупно")
        for opt in (self.mark, self.zoom):
            opt.toggled.connect(self.draw)
            controls.addWidget(opt)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        right.addWidget(scroll, 1)
        inner = QWidget()
        scroll.setWidget(inner)
        box = QVBoxLayout(inner)
        self.labels = []
        for _ in range(5):
            lab = QLabel()
            lab.setTextFormat(Qt.PlainText)
            lab.setAlignment(Qt.AlignCenter)
            lab.setMinimumSize(1, 1)
            lab.setWordWrap(True)
            box.addWidget(lab)
            self.labels.append(lab)
        self.note = QLabel()
        self.note.setWordWrap(True)
        right.addWidget(self.note)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(76)
        self.log.hide()
        layout.addWidget(self.log)
        layout.addWidget(
            QLabel(
                "Совпадение рисунка требует проверки специалистом. Обзорные изображения не предназначены для измерений."
            )
        )
        self.viewport = scroll.viewport()
        self.split = split

    def pick(self):
        paths = []
        for side in ("А", "Б"):
            p, _ = QFileDialog.getOpenFileName(
                self,
                "Стык " + side,
                str(Path(paths[0]).parent) if paths else "",
                "DCM (*.dcm *.DCM)",
            )
            if not p:
                return
            paths.append(p)
        self.start(paths, True)

    def start(self, paths, manual=False):
        if self.thread:
            return
        if len(paths) < 2:
            self.status.setText(
                "Сначала проиндексируйте минимум два DCM или выберите файлы вручную."
            )
            return
        if len(paths) > 100 and self.all.isChecked() and not manual:
            if (
                QMessageBox.question(
                    self,
                    "Все пары",
                    f"Будет до {len(paths)*(len(paths)-1)//2} сравнений серий. Это может занять несколько дней. Начать?",
                )
                != QMessageBox.Yes
            ):
                return
        self.table.clear()
        self.records.clear()
        self.log.clear()
        self.log.hide()
        self.clear()
        self.frames.clear()
        self.verdict.clear()
        self.stop = threading.Event()
        for w in [self.two, self.files, self.scan, self.all, self.export]:
            w.setEnabled(False)
        self.abort.setEnabled(True)
        full = self.all.isChecked()
        self.status.setText("Подготовка…")

        def work():
            def emit(k, d):
                self.mail.put((k, d))

            try:
                msg = search(paths, self.cache, self.stop, emit, manual, full)
            except Stopped:
                msg = "Остановлено. Результаты неполные. Индекс обработанных файлов сохранён."
            except Exception as e:
                msg = "Проверка не завершена. " + str(e)
            emit("done", msg)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.timer.start(100)

    def cancel(self):
        if self.thread:
            self.stop.set()

    def reject(self):
        if self.thread:
            self.cancel()
            self.status.setText("Остановка…")
        else:
            super().reject()

    def closeEvent(self, event):
        if self.thread:
            self.cancel()
            event.ignore()
        else:
            super().closeEvent(event)

    def poll(self):
        for _ in range(500):
            try:
                k, d = self.mail.get_nowait()
            except queue.Empty:
                break
            if k == "pair":
                p, q, _, _, v, s, m, n = d
                item = QTreeWidgetItem(
                    [Path(p).stem, Path(q).stem, f"{len(s):02}/{min(m,n):02}", v]
                )
                item.setData(0, Qt.UserRole, len(self.records))
                item.setToolTip(0, p)
                item.setToolTip(1, q)
                item.setForeground(3, QColor("#ffbe60" if s else "#9fb6cc"))
                self.records.append(d)
                self.table.addTopLevelItem(item)
                if len(self.records) == 1:
                    self.table.setCurrentItem(item)
            elif k == "issue":
                self.log.show()
                self.log.appendPlainText(d)
            elif k == "progress":
                self.status.setText(d)
            else:
                self.thread.join()
                self.thread = None
                self.timer.stop()
                self.status.setText(d)
                self.two.setEnabled(self.enabled_pair)
                for w in [self.scan, self.files, self.all]:
                    w.setEnabled(True)
                self.abort.setEnabled(False)
                self.export.setEnabled(bool(self.records))
                break

    def clear(self):
        self.data = None
        for w in self.labels:
            w.setMinimumSize(1, 1)
            w.clear()
        self.note.clear()

    def choose(self, item, *args):
        if not item:
            return
        self.record = self.records[item.data(0, Qt.UserRole)]
        p, q, _, _, v, s, m, n = self.record
        self.verdict.setText(f"{v}   ·   {len(s)} из {min(m,n)}   ·   серии {m} и {n}")
        self.frames.blockSignals(True)
        self.frames.clear()
        for r in s:
            i, j, flip, hits, same = r
            msg = (
                "пиксели идентичны"
                if same
                else f"участков {len(hits)}" + (" · отражение" if flip else "")
            )
            self.frames.addItem(f"Кадры {i}  /  {j}   ·   " + msg)
        self.options = s or [(i, i, False, [], False) for i in range(1, min(n, m) + 1)]
        if not s:
            self.frames.addItems(
                [f"Обзор {r[0]} ↔ {r[1]} без привязки" for r in self.options]
            )
        self.frames.blockSignals(False)
        self.load(0)
        QTimer.singleShot(0, self.draw)

    def load(self, idx):
        self.clear()
        if idx < 0:
            return
        p, q, a, b, *_ = self.record
        i, j, flip, hits, same = self.options[idx]
        try:
            self.data = [preview(p, a, i), preview(q, b, j)]
            self.labels[0].setText(f"{Path(p).name}   /   {i:02}")
            self.labels[2].setText(f"{Path(q).name}   /   {j:02}")
            self.note.setText(
                "Одинаковые пиксели всего кадра. Проверьте копии файлов."
                if same
                else (
                    (
                        "Одинаковый цвет связывает участки. Внизу выровненные фрагменты А и Б."
                        + (" Нижняя полоса отражена." if flip else "")
                    )
                    if hits
                    else (
                        "  ·  ".join(x[4] for x in self.data if x[4])
                        or "Согласованных участков не найдено."
                    )
                )
            )
            self.draw()
        except Exception as e:
            self.clear()
            self.note.setText(str(e))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "data", None):
            QTimer.singleShot(0, self.draw)

    def draw(self):
        if not self.data:
            return
        _, _, flip, hits, _ = self.options[self.frames.currentIndex()]
        available = max(240, self.viewport.width() - 44)
        ratio = 1000 / 1268 + (40 / (244 * len(hits)) if hits else 0)
        width = (
            1268
            if self.zoom.isChecked()
            else max(260, min(available, int((self.viewport.height() - 95) / ratio)))
        )
        rows = []
        for side, d in enumerate(self.data):
            view, parts = paint(d, side, flip, hits, self.mark.isChecked())
            self.labels[1 + 2 * side].setMinimumSize(width, int(width * 500 / 1268))
            self.labels[1 + 2 * side].setPixmap(
                pix(view).scaledToWidth(width, Qt.SmoothTransformation)
            )
            if parts:
                rows.append(np.hstack(parts))
        self.labels[4].setMinimumSize(1, 1)
        if rows:
            self.labels[4].setMinimumSize(width, int(width * 40 / rows[0].shape[1]))
            self.labels[4].setPixmap(
                pix(np.vstack(rows)).scaledToWidth(width, Qt.SmoothTransformation)
            )

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сравнения", "SmartVerify.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                out = csv.writer(f, delimiter=";")
                out.writerow(
                    [
                        "А",
                        "Б",
                        "Вывод",
                        "Кадры А",
                        "Кадры Б",
                        "Пары",
                        "Результат запуска",
                    ]
                )
                for p, q, _, _, v, s, m, n in self.records:
                    out.writerow(
                        [
                            p,
                            q,
                            v,
                            m,
                            n,
                            ", ".join(f"{r[0]} ↔ {r[1]}" for r in s),
                            self.status.text(),
                        ]
                    )
        except OSError as e:
            QMessageBox.warning(self, "CSV", str(e))


def launch(parent):
    dlg = VerifyDialog(parent)
    try:
        dlg.exec()
    finally:
        dlg.deleteLater()
