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
