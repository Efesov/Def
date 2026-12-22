"""Non-destructive transfer from RedUsersLab cards to one MacroRK report."""

import json
import math
from copy import deepcopy
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QPlainTextEdit,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QPushButton,
    QApplication,
)
import DefectCards as cards
import MacroRK


def add_line(w, hit, token, line):
    fr = w.current_record()
    if (
        not fr
        or w.frame_token != token
        or w.raw is None
        or hit >= len(fr["lines"])
        or list(fr["lines"][hit]) != line
    ):
        return w.info_message("Экспозиция или линия изменилась. Выберите линию заново.")
    ruler = fr.get("ruler")
    if ruler and line == list(ruler["line"]):
        return w.info_message("Это мерник. Выберите линию индикации.")
    card = dict(
        line=line,
        exposure=w.index + 1,
        location=1,
        interval=[0, 0],
        type="",
        count=1,
        size="",
        mark="",
        note="",
    )
    if ruler:
        try:
            coords = cards.project(ruler, line)
            interval = [math.floor(x + 0.5) for x in coords]
            if interval[0] < interval[1]:
                card.update(
                    ruler=deepcopy(ruler),
                    projection=coords,
                    interval=interval,
                    location=0,
                )
        except ValueError:
            pass
    editor = cards.Editor(w, card)
    if card["location"] == 1:
        editor.layout().insertRow(
            0, QLabel("Нет надёжной проекции. Выбран номер экспозиции.")
        )
    if editor.exec() != QDialog.DialogCode.Accepted:
        return
    if (
        w.frame_token != token
        or w.current_record() is not fr
        or hit >= len(fr["lines"])
        or list(fr["lines"][hit]) != line
    ):
        return w.info_message("Кадр изменился. Карточка не сохранена.")
    w.apply_change("defect_cards", list(fr.get("defect_cards", [])) + [editor.card])
    w.show_cards()


def report_copy(row, record, decision):
    if decision not in ("Годен", "Ремонт", "Не годен"):
        raise ValueError("Укажите решение специалиста.")
    draft = cards.draft(record)
    if not draft:
        raise ValueError("Для заключения добавьте карточку дефекта.")
    cells = json.loads(row["original_row"])
    if not isinstance(cells, list) or len(cells) < 26:
        raise ValueError("Неполная строка журнала.")
    cells[17], cells[20] = decision, draft
    copy = dict(
        row,
        defects=draft,
        result=decision,
        original_row=json.dumps(cells, ensure_ascii=False),
    )
    mapped = MacroRK.prepare(copy)
    if mapped[21] != len(record["frames"]):
        raise ValueError(
            f"В журнале V = {mapped[21]}, в файле {len(record['frames'])} эксп. Сверьте привязку и число кадров."
        )
    for i, fr in enumerate(record["frames"], 1):
        for card in fr.get("defect_cards", []):
            if card.get("exposure") != i:
                raise ValueError(f"Проверьте номер экспозиции в карточках кадра {i}.")
    _, _, n, _ = MacroRK.report_cells(mapped)
    if n != mapped[21]:
        raise ValueError(
            "Макрос изменяет число экспозиций. Сверьте V и диаметр в журнале."
        )
    return copy, mapped


class Preview(QDialog):
    def __init__(self, w, row, draft, snapshot):
        super().__init__(w)
        self.setWindowTitle("Заключение по карточкам · Макрос РК")
        self.resize(740, 640)
        layout = QVBoxLayout(self)

        def label(value):
            el = QLabel(value)
            el.setTextFormat(Qt.TextFormat.PlainText)
            el.setWordWrap(True)
            layout.addWidget(el)

        label(
            f"{row['report']}   /   {row['line']}   /   {row['joint']}    ·    строка {row['row_number']}\n{w.path}"
        )
        for title, txt in [
            (f"Журнал  ·  R — {row['result']}  ·  U", row["defects"]),
            ("Новая U из карточек всех экспозиций", draft),
        ]:
            label(title)
            box = QPlainTextEdit()
            box.setPlainText(txt or "—")
            box.setReadOnly(True)
            layout.addWidget(box)
        copy = QPushButton("Копировать новую U")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(draft))
        layout.addWidget(copy)
        self.decision = QComboBox()
        self.decision.addItems(["Выберите решение R", "Годен", "Ремонт", "Не годен"])
        layout.addWidget(self.decision)
        label("Распределение в бланке · проверьте строки без карточек")
        self.distribution = QPlainTextEdit()
        self.distribution.setReadOnly(True)
        self.distribution.setPlaceholderText(
            "Выберите решение R для проверки строк заключения."
        )
        layout.addWidget(self.distribution)
        label(
            "Учтены только карточки. Отдельные измерения H и подсказки ИИ не включены. Новая U целиком заменит старую в копии строки. Excel и архив не изменятся. Проверьте перекрытия, размеры и знаки."
        )
        check = QCheckBox("Проверил стык, все записи U и решение R")
        layout.addWidget(check)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        go = buttons.addButton(
            "Продолжить в «Макрос РК»", QDialogButtonBox.ButtonRole.AcceptRole
        )
        go.setEnabled(False)
        check.toggled.connect(
            lambda yes: go.setEnabled(yes and self.decision.currentIndex() > 0)
        )
        check.setEnabled(False)

        def rebuild(index):
            check.setChecked(False)
            check.setEnabled(False)
            self.distribution.clear()
            if index == 0:
                return
            try:
                _, data = report_copy(row, snapshot, self.decision.currentText())
                _, detail, n, split = MacroRK.report_cells(data)
                lines = []
                for i in range(21, 21 + n):
                    state = "   ·   " + str(detail[f"P{i}"]) if split else ""
                    lines.append(
                        f"{i-20:02}   ·   {detail[f'J{i}']}   ·   {detail[f'M{i}']}{state}"
                    )
                self.distribution.setPlainText("\n".join(lines))
                check.setEnabled(True)
            except Exception as exc:
                self.distribution.setPlainText(str(exc))

        self.decision.currentIndexChanged.connect(rebuild)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def launch(w):
    try:
        row = w.get_current_journal_link()
        snapshot = deepcopy(w.record)
        draft = cards.draft(snapshot)
        if not draft:
            return w.info_message("Добавьте карточки дефектов в Ctrl+K.")
        dlg = Preview(w, row, draft, snapshot)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if w.get_current_journal_link() != row or cards.draft(w.record) != draft:
            raise ValueError(
                "Связь или карточки изменились. Откройте предпросмотр заново."
            )
        copy, mapped = report_copy(row, snapshot, dlg.decision.currentText())
        dialog = MacroRK.Dialog(w, copy, mapped)
        dialog.setWindowTitle("Макрос РК · заключение по карточкам")
        dialog.exec()
    except Exception as exc:
        w.error(str(exc))
