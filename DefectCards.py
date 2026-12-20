"""Experimental 1.5.2 entry point. Separate Qt data directory."""

import math
import re
import sys
from copy import deepcopy
from PySide6.QtCore import Qt, QPointF, QRectF, QUrl
from PySide6.QtGui import QKeySequence, QShortcut, QTransform, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QSpinBox,
    QMenu,
    QPushButton,
)
import DefectVision as dv
import RedUsersLab as archive

VERSION = dv.VERSION = archive.VERSION = "1.5.2"
TYPES = [t for t in dv.DEFECT_TYPES if re.fullmatch(r"[A-F][a-d]|O", t.split()[0])]


def project(ruler, line):
    """Project both endpoints onto the oriented segment. Never extrapolate."""
    x, y, a, b = ruler["line"]
    dx, dy = a - x, b - y
    den = dx * dx + dy * dy
    first, last = ruler["marks"]
    if den <= 0 or first == last:
        raise ValueError("Нужны две разные отметки.")
    values = []
    for px, py in (line[:2], line[2:]):
        fraction = ((px - x) * dx + (py - y) * dy) / den
        if not 0 <= fraction <= 1:
            raise ValueError(
                "Проекция вне заданного участка мерника. Задайте более широкий участок."
            )
        values.append(first + fraction * (last - first))
    return sorted(values)


def fragment(card):
    if card["type"] not in TYPES:
        raise ValueError("Выберите тип индикации.")
    start, end = card["interval"]
    mode = card.get("location", 0)
    if mode == 1:
        prefix = f"{card['exposure']})"
    elif mode == 2:
        if start <= 0 or end != 0:
            raise ValueError(
                "Для участка до нулевой отметки задайте начало > 0 и конец 0."
            )
        prefix = f"({start}-0)"
    elif 0 <= start < end:
        prefix = f"({start}-{end})"
    else:
        raise ValueError("Начало должно быть меньше конца.")
    count = card["count"]
    mark = card["mark"]
    size = card["size"].strip().replace(".", ",").replace("х", "x").replace("×", "x")
    if size and not re.fullmatch(r"[0-9]+(?:,[0-9]+)?(?:x[0-9]+(?:,[0-9]+)?)?", size):
        raise ValueError("Пример размера: 0,6x2,0 или 25,0.")
    if mark not in ("<", ">"):
        raise ValueError("Укажите знак вручную.")
    detail = ""
    if card["type"].split()[0] == "Ac" and card.get("pore", "").strip():
        pore = (
            card["pore"].strip().replace(".", ",").replace("х", "x").replace("×", "x")
        )
        if not size or not re.fullmatch(
            r"[0-9]+(?:,[0-9]+)?(?:x[0-9]+(?:,[0-9]+)?)?", pore
        ):
            raise ValueError("Проверьте длину Ac и размеры Aa.")
        detail = "Aa" + pore
    return f"{prefix}{count if count>1 else ''}{card['type'].split()[0]}{size}{detail}{mark};;"


def draft(record):
    groups = []
    for frame in record["frames"]:
        previous = None
        for card in frame.get("defect_cards", []):
            part = fragment(card)
            prefix, body = part.split(")", 1)
            if prefix == previous:
                groups[-1] = groups[-1][:-1] + " " + body
            else:
                groups.append(part)
            previous = prefix
    return " ".join(groups)


class Editor(QDialog):
    def __init__(self, parent, card):
        super().__init__(parent)
        self.setWindowTitle(f"Карточка индикации · Экспозиция {parent.index+1}")
        self.card = deepcopy(card)
        form = QFormLayout(self)
        self.location = QComboBox()
        self.location.addItems(
            ["Интервал мерника", "Номер экспозиции", "До нулевой отметки"]
        )
        self.location.setCurrentIndex(card.get("location", 0))
        form.addRow("Привязка U", self.location)
        self.bounds = []
        for title, n in zip(("Начало, мм", "Конец, мм"), card["interval"]):
            control = QSpinBox()
            control.setRange(0, 10000000)
            control.setValue(n)
            self.bounds.append(control)
            form.addRow(title, control)
        self.kind = QComboBox()
        self.kind.addItem("Выберите тип")
        self.kind.addItems(TYPES)
        self.kind.setCurrentText(card["type"])
        form.addRow("Тип", self.kind)
        self.count = QSpinBox()
        self.count.setRange(1, 10000)
        self.count.setValue(card["count"])
        form.addRow("Количество", self.count)
        self.size = QLineEdit(card["size"])
        self.size.setPlaceholderText("Например, 0,6x2,0")
        form.addRow("Размер, мм", self.size)
        self.pore = QLineEdit(card.get("pore", ""))
        self.pore.setPlaceholderText("Для Ac, например 1,5x0,5")
        form.addRow("Пора Aa в Ac", self.pore)
        self.mark = QComboBox()
        self.mark.addItems(["Выберите знак", "<", ">"])
        self.mark.setCurrentText(card["mark"])
        form.addRow("Оценка специалиста", self.mark)
        self.note = QLineEdit(card["note"])
        form.addRow("Примечание", self.note)
        self.preview = parent.label()
        self.preview.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow("Фрагмент U", self.preview)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.save = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save.setText("Сохранить")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        for ctrl in [*self.bounds, self.count]:
            ctrl.valueChanged.connect(self.refresh)
        for ctrl in [self.mark, self.kind, self.location]:
            ctrl.currentTextChanged.connect(self.refresh)
        for ctrl in [self.note, self.size, self.pore]:
            ctrl.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *args):
        loc = self.location.currentIndex()
        self.bounds[0].setEnabled(loc != 1)
        self.bounds[1].setEnabled(loc == 0)
        if loc == 2:
            self.bounds[1].setValue(0)
        ac = self.kind.currentText().startswith("Ac ")
        self.pore.setEnabled(ac)
        self.card.update(
            location=loc,
            pore=self.pore.text() if ac else "",
            interval=[c.value() for c in self.bounds],
            type=self.kind.currentText(),
            count=self.count.value(),
            size=self.size.text(),
            mark=self.mark.currentText(),
            note=self.note.text(),
        )
        try:
            self.preview.setText(fragment(self.card))
            self.save.setEnabled(True)
        except ValueError as exc:
            self.preview.setText(str(exc))
            self.save.setEnabled(False)


class LineCanvas(archive.MeasurementCanvas):
    """Right-click on a finished line. Preserve cancellation of unfinished tools."""

    menu_handler = None

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.RightButton
            and self.image is not None
            and self.start is None
            and not self.dragging
            and self.menu_handler
        ):
            self.setFocus()
            self.menu_handler(event.position())
            event.accept()
            return
        super().mousePressEvent(event)

    def hit_line(self, point):
        point = QPointF(point)
        transform = QTransform()
        self.apply_transform(transform)
        closest = None
        best = 9.0
        labels = []
        for i, (x, y, a, b) in enumerate(self.lines):
            p = transform.map(QPointF(x, y))
            q = transform.map(QPointF(a, b))
            segment = q - p
            length2 = QPointF.dotProduct(segment, segment)
            t = QPointF.dotProduct(point - p, segment) / length2 if length2 else 0
            d = point - (p + segment * max(0.0, min(1.0, t)))
            dist = math.hypot(d.x(), d.y())
            if dist <= best:
                best = dist
                closest = i
            if self.show_measurements:
                length = math.hypot(a - x, b - y)
                unit = (
                    f"{length*self.measurement_scale:.3f} мм"
                    if self.measurement_scale > 0
                    else f"{length:.2f} px"
                )
                label = f"{i+1}: {unit}".replace(".", ",")
                w = self.fontMetrics().horizontalAdvance(label) + 16
                h = self.fontMetrics().height() + 8
                center = (p + q) * 0.5
                rect = QRectF(center.x() - w / 2, center.y() - h - 5, w, h)
                if rect.top() < 0:
                    rect.moveTop(center.y() + 5)
                if rect.contains(point):
                    labels.append(i)
        return labels[-1] if labels else closest


dv.ImageCanvas = LineCanvas


class RedUsersLab152(archive.RedUsersLab151):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RedUsersLab 1.5.2 · Тестовая версия · Отдельные данные")
        layout = self.scroll_tab("Дефекты")
        self.page = self.tabs.count() - 1
        key = QShortcut(QKeySequence("Ctrl+K"), self)
        key.activated.connect(self.show_cards)
        self.cards_button = self.button("ДЕФЕКТЫ  ·  Ctrl+K", self.show_cards)
        self.cards_button.setStyleSheet(
            "background:#8c2323;font-weight:bold;color:white"
        )
        self.centralWidget().layout().itemAt(0).layout().insertWidget(
            2, self.cards_button
        )
        self.deleted_lines = {}
        self.lines_hidden = False
        self.view.menu_handler = self.line_popup
        self.line_button = QPushButton("Линии")
        self.line_button.setToolTip(
            "Управление измерениями текущей экспозиции. Правый клик по линии или подписи."
        )
        self.centralWidget().layout().itemAt(0).layout().insertWidget(
            3, self.line_button
        )
        self.line_menu = QMenu(self.line_button)
        self.line_button.setMenu(self.line_menu)
        self.line_menu.aboutToShow.connect(
            lambda: self.populate_lines(self.line_menu, None)
        )
        self.line_button.setEnabled(False)
        undo = QShortcut(QKeySequence("Ctrl+Z"), self.view)
        undo.setContext(Qt.ShortcutContext.WidgetShortcut)
        undo.activated.connect(self.restore_lines)
        self.shortcuts.append(undo)
        norms = self.tabs.widget(3).widget().layout()
        norms.insertWidget(
            norms.count() - 1,
            self.button(
                "ГОСТ 7512-82 ↗",
                lambda: self.open_standard(
                    "https://files.stroyinf.ru/Data2/1/4294852/4294852744.htm"
                ),
            ),
        )
        norms.insertWidget(
            norms.count() - 1,
            self.button(
                "ГОСТ ISO 17636-2-2017 ↗",
                lambda: self.open_standard(
                    "https://files.stroyinf.ru/Index2/1/4293738/4293738922.htm"
                ),
            ),
        )
        self.shortcuts.append(key)
        layout.addWidget(
            self.label(
                "ТЕСТОВАЯ ВЕРСИЯ  •  Ctrl+K\n1. Проведите линию от первой отметки мерника ко второй и укажите их значения.\n2. Проведите новую линию вдоль индикации. Проверьте проекцию и округление до целых мм."
            )
        )
        self.ruler_info = self.label()
        layout.addWidget(self.ruler_info)
        self.row(
            layout,
            self.button("Линия", lambda: self.tool("line")),
            self.button("Задать мерник", self.set_ruler),
        )
        layout.addWidget(
            self.button("Карточка по последней линии", lambda: self.edit_card(False))
        )
        layout.addWidget(self.button("Карточка вручную", lambda: self.edit_card(True)))
        self.cards = QListWidget()
        self.cards.setMinimumHeight(100)
        layout.addWidget(self.cards)
        self.row(
            layout,
            self.button("Изменить", lambda: self.edit_card(True, True)),
            self.button("Удалить", self.remove_card),
        )
        layout.addWidget(
            self.label(
                "Черновик U по всем экспозициям в порядке кадров. Проверьте совпадения на перекрытиях и формат записи."
            )
        )
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output)
        layout.addWidget(self.button("Копировать черновик U", self.copy_draft))
        layout.addWidget(
            self.label(
                "Журнал, решение и масштаб мм/пиксель не меняются. Линейная проекция только для прямого участка. Для записи (300-0) выберите «Карточка вручную» → «До нулевой отметки»."
            )
        )
        layout.addStretch()
        self.refresh_cards()

    def open_standard(self, url):
        if not QDesktopServices.openUrl(QUrl(url)):
            self.error("Не удалось открыть ссылку в браузере.")

    def update_line_button(self):
        fr = self.current_record()
        count = len(fr["lines"]) if fr else 0
        self.line_button.setText(
            ("Скрыты" if self.lines_hidden else "Линии") + f" · {count}"
        )
        self.line_button.setEnabled(fr is not None and self.raw is not None)

    def update_overlays(self):
        super().update_overlays()
        if self.lines_hidden:
            self.view.lines = []
        self.update_line_button()

    def toggle_lines(self):
        self.lines_hidden = not self.lines_hidden
        self.update_overlays()

    def line_popup(self, point):
        if self.raw is None:
            return
        menu = QMenu(self)
        self.populate_lines(menu, self.view.hit_line(point))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.view.mapToGlobal(point.toPoint()))

    def populate_lines(self, menu, hit):
        if getattr(menu, "line_submenu", None) is not None:
            menu.line_submenu.deleteLater()
            menu.line_submenu = None
        menu.clear()
        menu.setStyleSheet(
            "QMenu{background:#19212b;color:#e3eaf3;border:1px solid #425063;padding:4px}QMenu::item{padding:7px 18px}QMenu::item:selected{background:#8c2323}QMenu::item:disabled{color:#8e9ba9}QMenu::separator{height:1px;background:#374151;margin:4px}"
        )
        fr = self.current_record()
        if fr is None:
            return
        lines = fr["lines"]
        snapshot = deepcopy(lines)
        token = self.frame_token

        def add(m, title, fn, enabled=True):
            action = m.addAction(title)
            action.setEnabled(bool(enabled))

            def execute(checked=False):
                if (
                    token == self.frame_token
                    and fr is self.current_record()
                    and lines == snapshot
                ):
                    fn()

            action.triggered.connect(execute)

        menu.addAction(f"Экспозиция {self.index+1}  ·  Линий {len(lines)}").setEnabled(
            False
        )
        menu.addSeparator()
        if hit is not None:
            add(menu, f"Удалить линию № {hit+1}", lambda: self.delete_lines(hit))
        if lines:
            sub = QMenu("Удалить по номеру", menu)
            menu.line_submenu = sub
            menu.addMenu(sub)
            for n, (x, y, a, b) in enumerate(lines):
                pixels = math.hypot(a - x, b - y)
                title = f"№ {n+1}   ·   {pixels:.2f} px"
                if self.scale.value() > 0:
                    title += f"   ·   {pixels*self.scale.value():.3f} мм"
                add(sub, title.replace(".", ","), lambda i=n: self.delete_lines(i))
        add(menu, "Удалить последнюю", self.undo_line, lines)
        add(menu, "Очистить линии этой экспозиции…", self.clear_lines, lines)
        add(
            menu,
            "Вернуть удалённые линии",
            self.restore_lines,
            self.deleted_lines.get(self.index),
        )
        menu.addSeparator()
        add(
            menu,
            "Показать линии" if self.lines_hidden else "Скрыть линии",
            self.toggle_lines,
            lines,
        )
        add(
            menu,
            "Скрыть подписи" if self.view.show_measurements else "Показать подписи",
            self.toggle_measurement_labels,
            lines and not self.lines_hidden,
        )

    def undo_line(self):
        fr = self.current_record()
        if fr and fr["lines"]:
            self.delete_lines(len(fr["lines"]) - 1)

    def clear_lines(self):
        self.delete_lines(None)

    def delete_lines(self, index):
        fr = self.current_record()
        if not fr or self.raw is None or not fr["lines"]:
            return
        lines = fr["lines"]
        if index is None:
            if not archive.ask(
                self,
                f"Удалить все линии ({len(lines)}) на экспозиции № {self.index+1}?\\nМерник, калибровка и карточки сохранятся.",
            ):
                return
            if fr is not self.current_record():
                return
            removed = list(enumerate(lines))
        elif 0 <= index < len(lines):
            removed = [(index, lines[index])]
        else:
            return
        for i, _ in reversed(removed):
            lines.pop(i)
        if self.commit_lines():
            history = self.deleted_lines.setdefault(self.index, [])
            history.append(removed)
            del history[:-30]
            self.statusBar().showMessage(
                "Удалено линий: "
                + str(len(removed))
                + ". Вернуть можно через меню «Линии».",
                5000,
            )
        else:
            for i, line in removed:
                lines.insert(i, line)
            self.update_overlays()
            self.update_measurements()

    def commit_lines(self):
        self.view.start = None
        self.view.dragging = False
        self.lines_hidden = False
        self.update_overlays()
        self.update_measurements()
        return self.save_record()

    def restore_lines(self):
        fr = self.current_record()
        history = self.deleted_lines.get(self.index)
        if not fr or self.raw is None or not history:
            return
        removed = history[-1]
        for i, line in removed:
            fr["lines"].insert(i, line)
        if self.commit_lines():
            history.pop()
            self.statusBar().showMessage("Линии восстановлены.", 2500)
        else:
            for i, _ in reversed(removed):
                fr["lines"].pop(i)
            self.update_overlays()
            self.update_measurements()

    def show_cards(self):
        if self.tabs.isHidden():
            self.toggle_panels()
        self.tabs.setCurrentIndex(self.page)

    def select_file(self, *args):
        previous = self.file_token
        super().select_file(*args)
        if self.file_token != previous:
            self.deleted_lines.clear()
            self.lines_hidden = False
            self.update_line_button()
        self.refresh_cards()

    def select_frame(self, index):
        self.lines_hidden = False
        super().select_frame(index)
        self.update_line_button()
        self.refresh_cards()

    def on_selection(self, kind, data):
        stay = kind == "line" and self.tabs.currentIndex() == self.page
        if kind == "line":
            self.lines_hidden = False
        super().on_selection(kind, data)
        if stay:
            self.tabs.setCurrentIndex(self.page)

    def refresh_cards(self):
        self.cards.clear()
        self.output.clear()
        self.ruler_info.setText("Откройте снимок.")
        fr = self.current_record()
        if fr is None:
            return
        ruler = fr.get("ruler")
        desc = " → ".join(map(str, ruler["marks"])) + " мм" if ruler else "не задан"
        self.ruler_info.setText(f"Экспозиция {self.index+1} · Мерник {desc}")
        for card in fr.get("defect_cards", []):
            self.cards.addItem(fragment(card) + "  " + card["note"])
        self.output.setPlainText(draft(self.record))

    def apply_change(self, key, value):
        fr = self.current_record()
        dv.verify_source(self.path, self.stamp)
        old = fr.get(key)
        fr[key] = value
        if not self.save_record():
            if old is None:
                fr.pop(key, None)
            else:
                fr[key] = old
        self.refresh_cards()

    def set_ruler(self):
        fr = self.current_record()
        if not fr or self.raw is None or not fr["lines"]:
            return self.info_message("Проведите линию между отметками мерника.")
        marks = []
        for label in ("Начальная", "Конечная"):
            value, ok = QInputDialog.getInt(
                self, "Мерник", label + " отметка, мм", 0, 0, 10000000
            )
            if not ok:
                return
            marks.append(value)
        line = list(fr["lines"][-1])
        ruler = dict(line=line, marks=marks)
        try:
            project(ruler, line)
            if fr.get("ruler") and not archive.ask(
                self,
                "Заменить мерник? Ранее сохранённые карточки сохранят прежние координаты.",
            ):
                return
            self.apply_change("ruler", ruler)
        except (ValueError, OSError) as exc:
            self.error(exc)

    def edit_card(self, manual, editing=False):
        fr = self.current_record()
        if not fr or self.raw is None:
            return self.info_message("Откройте экспозицию.")
        cards = list(fr.get("defect_cards", []))
        index = self.cards.currentRow()
        if editing and index < 0:
            return self.info_message("Выберите карточку.")
        card = (
            cards[index]
            if editing
            else dict(
                interval=[0, 0],
                type="",
                count=1,
                size="",
                mark="",
                note="",
                exposure=self.index + 1,
            )
        )
        try:
            if not manual:
                ruler = fr.get("ruler")
                if not ruler or not fr["lines"]:
                    raise ValueError("Задайте мерник и проведите линию индикации.")
                line = list(fr["lines"][-1])
                if line == ruler["line"]:
                    raise ValueError("Проведите новую линию вдоль индикации.")
                coords = project(ruler, line)
                card.update(
                    line=line,
                    ruler=deepcopy(ruler),
                    projection=coords,
                    interval=[math.floor(v + 0.5) for v in coords],
                )
            editor = Editor(self, card)
            if editor.exec() != QDialog.DialogCode.Accepted:
                return
            if editing:
                cards[index] = editor.card
            else:
                cards.append(editor.card)
            self.apply_change("defect_cards", cards)
        except (ValueError, OSError) as exc:
            self.error(exc)

    def remove_card(self):
        index = self.cards.currentRow()
        if index < 0:
            return
        cards = list(self.current_record()["defect_cards"])
        if archive.ask(self, "Удалить карточку " + fragment(cards[index]) + "?"):
            del cards[index]
            try:
                self.apply_change("defect_cards", cards)
            except (ValueError, OSError) as exc:
                self.error(exc)

    def copy_draft(self):
        if self.output.toPlainText():
            QApplication.clipboard().setText(self.output.toPlainText())
            self.statusBar().showMessage("Черновик U скопирован", 2000)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("RedUsersLab152Preview")
    app.setOrganizationName("DefectVisionNDT")
    app.setApplicationDisplayName("RedUsersLab")
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet(dv.STYLE)
    sys.excepthook = dv.exception_hook
    window = RedUsersLab152()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
