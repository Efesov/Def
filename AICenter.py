"""RedUsersLab AI 1.5.5.4 • © Алексей Ефесов. Local review catalogue."""

import hashlib
import json
import os
import shutil
import threading
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QAbstractTableModel, QModelIndex
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QComboBox,
    QTableView,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QHeaderView,
    QAbstractItemView,
    QFileDialog,
    QMessageBox,
    QWidget,
    QProgressBar,
    QCheckBox,
)
import Atlas
import DefectVision as dv
import RedUsersLab as archive

KEY = "indication_reviews_v1"
VERSION = Atlas.VERSION = "1.5.5.4"
STATUS = {
    "positive": "Подтверждено",
    "negative": "Отклонено",
    "empty": "Нет решений",
    "issue": "Проверить",
    "conflict": "Конфликт",
}
MODES = {
    "manual": "Вручную",
    "round": "Округлые",
    "edge": "Края",
    "centre": "Центр",
    "group": "Группы пор",
}
