"""Experimental 1.5.2 entry point. Separate Qt data directory."""

import math
import re
import sys
from copy import deepcopy
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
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
    if not (0 <= start < end):
        raise ValueError("Начало должно быть меньше конца.")
    count = card["count"]
    mark = card["mark"]
    size = card["size"].strip().replace(".", ",").replace("х", "x").replace("×", "x")
    if size and not re.fullmatch(r"[0-9]+(?:,[0-9]+)?(?:x[0-9]+(?:,[0-9]+)?)?", size):
        raise ValueError("Пример размера: 0,6x2,0 или 25,0.")
    if mark not in ("<", ">"):
        raise ValueError("Укажите знак вручную.")
    return f"({start}-{end}){count if count>1 else ''}{card['type'].split()[0]}{size}{mark};;"


def draft(record):
    return " ".join(
        fragment(c) for f in record["frames"] for c in f.get("defect_cards", [])
    )


class Editor(QDialog):
    def __init__(self, parent, card):
        super().__init__(parent)
        self.setWindowTitle(f"Карточка индикации · Экспозиция {parent.index+1}")
        self.card = deepcopy(card)
        form = QFormLayout(self)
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
        for ctrl in [self.mark, self.kind]:
            ctrl.currentTextChanged.connect(self.refresh)
        for ctrl in [self.note, self.size]:
            ctrl.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *args):
        self.card.update(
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
                "Журнал, решение и масштаб мм/пиксель не меняются. Линейная проекция применима только на прямом участке без перехода через ноль."
            )
        )
        layout.addStretch()
        self.refresh_cards()

    def show_cards(self):
        if self.tabs.isHidden():
            self.toggle_panels()
        self.tabs.setCurrentIndex(self.page)

    def select_file(self, *args):
        super().select_file(*args)
        self.refresh_cards()

    def select_frame(self, index):
        super().select_frame(index)
        self.refresh_cards()

    def on_selection(self, kind, data):
        stay = kind == "line" and self.tabs.currentIndex() == self.page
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
