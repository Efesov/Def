import sys
import os
import math
import html
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pydicom
import tifffile

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import (
    QImage, QPixmap, QPen, QColor,
    QPainter, QTextDocument, QPdfWriter,
    QShortcut, QKeySequence
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QListWidget, QFileDialog,
    QGraphicsView, QGraphicsScene,
    QSlider, QCheckBox, QComboBox,
    QDoubleSpinBox, QLineEdit, QMessageBox,
    QGroupBox, QFormLayout, QScrollArea,
    QPlainTextEdit, QSplitter
)


APP_NAME = "DefectVision NDT PRO 1.2"

FORMATS = {
    ".dcm", ".dicom", ".diconde",
    ".tif", ".tiff", ".png",
    ".bmp", ".jpg", ".jpeg"
}

DCM_FORMATS = {
    ".dcm", ".dicom", ".diconde"
}

PIXEL_TAGS = (
    "PixelData",
    "FloatPixelData",
    "DoubleFloatPixelData"
)


STYLE = """
QMainWindow, QWidget {
    background-color: #10151d;
    color: #e6edf3;
    font-family: Segoe UI;
    font-size: 13px;
}

QGroupBox {
    border: 1px solid #344151;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 12px;
    font-weight: bold;
    color: #50c7ff;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}

QPushButton {
    background-color: #223044;
    border: 1px solid #384960;
    padding: 8px;
    border-radius: 5px;
}

QPushButton:hover {
    background-color: #245778;
    border: 1px solid #40baff;
}

QPushButton:checked {
    background-color: #007da7;
}

QPushButton:pressed {
    background-color: #0369a1;
}

QListWidget, QLineEdit, QComboBox,
QDoubleSpinBox, QPlainTextEdit {
    background-color: #171f2b;
    border: 1px solid #344151;
    border-radius: 4px;
    padding: 5px;
}

QListWidget::item {
    padding: 7px;
}

QListWidget::item:selected {
    background-color: #075985;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #344151;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #38bdf8;
    width: 15px;
    margin: -5px 0;
    border-radius: 7px;
}

QGraphicsView {
    background-color: #040608;
    border: 1px solid #344151;
}

QStatusBar {
    background-color: #172232;
    color: #7dd3fc;
}
"""


# ==========================================
# ДИАГНОСТИКА DICOM / DICONDE
# ==========================================

def create_diagnostic(path):

    report = [
        "DEFECTVISION NDT PRO 1.2",
        "ДИАГНОСТИКА DICOM / DICONDE",
        "=" * 65,
        "Дата: " + datetime.now().strftime(
            "%d.%m.%Y %H:%M:%S"
        ),
        ""
    ]

    try:
        size = os.path.getsize(path)

        report.append(
            f"Размер файла: {size} байт"
        )

        report.append(
            f"Размер файла: {size / 1048576:.3f} МБ"
        )

        with open(path, "rb") as file:
            header = file.read(132)

        report.append(
            "Сигнатура DICM: "
            + (
                "ЕСТЬ"
                if header[128:132] == b"DICM"
                else "НЕТ"
            )
        )

    except Exception as error:

        report.append(
            "Ошибка доступа: "
            + type(error).__name__
        )

        return "\n".join(report)

    report.append(
        "Версия pydicom: "
        + pydicom.__version__
    )

    try:
        ds = pydicom.dcmread(path)

        report.append(
            "Стандартное чтение: УСПЕШНО"
        )

    except Exception as error:

        report.append(
            "Ошибка стандартного чтения: "
            + type(error).__name__
        )

        try:
            ds = pydicom.dcmread(
                path,
                force=True
            )

            report.append(
                "Принудительное диагностическое "
                "чтение выполнено."
            )

            report.append(
                "Структура требует дополнительной проверки."
            )

        except Exception as second_error:

            report.append(
                "Ошибка повторного чтения: "
                + type(second_error).__name__
            )

            return "\n".join(report)

    report.append("")
    report.append("ПАРАМЕТРЫ ИЗОБРАЖЕНИЯ")
    report.append("-" * 65)

    fields = [
        "Rows",
        "Columns",
        "BitsAllocated",
        "BitsStored",
        "HighBit",
        "PixelRepresentation",
        "SamplesPerPixel",
        "PhotometricInterpretation",
        "NumberOfFrames",
        "PixelSpacing",
        "ImagerPixelSpacing",
        "SOPClassUID",
        "RescaleSlope",
        "RescaleIntercept",
        "PlanarConfiguration",
        "LossyImageCompression"
    ]

    for name in fields:

        try:
            value = getattr(
                ds,
                name,
                "НЕ НАЙДЕНО"
            )

            report.append(
                f"{name}: {value}"
            )

        except Exception:

            report.append(
                f"{name}: ОШИБКА ЧТЕНИЯ"
            )

    try:

        meta = getattr(
            ds,
            "file_meta",
            None
        )

        syntax = getattr(
            meta,
            "TransferSyntaxUID",
            "НЕ НАЙДЕНО"
        )

        report.append(
            f"TransferSyntaxUID: {syntax}"
        )

        if hasattr(syntax, "name"):

            report.append(
                f"Тип кодирования: {syntax.name}"
            )

    except Exception:

        report.append(
            "Ошибка чтения TransferSyntaxUID"
        )

    report.append("")
    report.append("ПИКСЕЛЬНЫЕ ДАННЫЕ")
    report.append("-" * 65)

    for tag_name in PIXEL_TAGS:

        try:

            exists = tag_name in ds

            report.append(
                tag_name + ": "
                + ("ЕСТЬ" if exists else "НЕТ")
            )

        except Exception:

            report.append(
                tag_name + ": ОШИБКА"
            )

    report.append("")
    report.append("СТРУКТУРА ТЕГОВ")
    report.append("-" * 65)

    element_count = [0]

    def inspect(dataset, depth=0):

        if depth > 12:
            report.append(
                "Достигнут предел вложенности."
            )
            return

        for tag in dataset.keys():

            if element_count[0] >= 20000:
                return

            element_count[0] += 1

            try:

                elem = dataset[tag]

                prefix = "  " * depth

                line = (
                    f"{prefix}{elem.tag} "
                    f"VR={elem.VR} "
                    f"{elem.name}"
                )

                if elem.VR == "SQ":

                    report.append(
                        line
                        + f" | Элементов: {len(elem.value)}"
                    )

                    for index, child in enumerate(
                        elem.value
                    ):

                        if element_count[0] >= 20000:
                            break

                        report.append(
                            prefix
                            + f"  Объект №{index + 1}"
                        )

                        inspect(
                            child,
                            depth + 1
                        )

                elif isinstance(
                    elem.value,
                    (bytes, bytearray)
                ):

                    byte_count = len(
                        elem.value
                    )

                    report.append(
                        line
                        + f" | Размер: {byte_count} байт"
                    )

                    if byte_count > 100000:

                        report.append(
                            prefix
                            + ">>> КРУПНЫЙ БЛОК ДАННЫХ"
                        )

                else:

                    report.append(line)

            except Exception as error:

                report.append(
                    f"{tag}: ошибка "
                    + type(error).__name__
                )

    try:

        inspect(ds)

    except Exception as error:

        report.append(
            "Ошибка обхода структуры: "
            + type(error).__name__
        )

    if element_count[0] >= 20000:

        report.append(
            "Отчёт ограничен 20000 элементами."
        )

    report.append("")
    report.append("=" * 65)
    report.append("КОНЕЦ ДИАГНОСТИКИ")

    return "\n".join(report)


# ==========================================
# ЧТЕНИЕ СНИМКОВ
# ==========================================

def read_image(path):

    ext = Path(path).suffix.lower()

    metadata = {}

    invert = False

    if ext in DCM_FORMATS:

        ds = pydicom.dcmread(path)

        if not any(
            name in ds for name in PIXEL_TAGS
        ):

            raise ValueError(
                "Стандартные пиксельные данные "
                "DICONDE не обнаружены.\n\n"
                "Необходимо выполнить диагностику DCM."
            )

        if int(
            getattr(ds, "SamplesPerPixel", 1)
        ) != 1:

            raise ValueError(
                "Требуется монохромное изображение."
            )

        if int(
            getattr(ds, "NumberOfFrames", 1)
        ) != 1:

            raise ValueError(
                "Многокадровый DICOM "
                "пока не поддерживается."
            )

        photo = str(
            getattr(
                ds,
                "PhotometricInterpretation",
                ""
            )
        )

        if photo not in {
            "MONOCHROME1",
            "MONOCHROME2"
        }:

            raise ValueError(
                "Неизвестный тип представления пикселей."
            )

        raw = ds.pixel_array.copy()

        from pydicom.pixels import apply_modality_lut

        source = apply_modality_lut(
            raw,
            ds
        )

        invert = photo == "MONOCHROME1"

        metadata = {
            "Формат": "DICOM / DICONDE",
            "Производитель": str(
                getattr(ds, "Manufacturer", "—")
            ),
            "Модель": str(
                getattr(ds, "ManufacturerModelName", "—")
            ),
            "Bits Stored": str(
                getattr(ds, "BitsStored", "—")
            ),
            "Bits Allocated": str(
                getattr(ds, "BitsAllocated", "—")
            ),
            "Pixel Spacing": str(
                getattr(ds, "PixelSpacing", "—")
            ),
            "Imager Pixel Spacing": str(
                getattr(ds, "ImagerPixelSpacing", "—")
            )
        }

    elif ext in {".tif", ".tiff"}:

        with tifffile.TiffFile(path) as tif:

            if len(tif.pages) != 1:

                raise ValueError(
                    "Требуется одностраничный TIFF."
                )

            page = tif.pages[0]

            raw = page.asarray()

            invert = (
                page.photometric is not None
                and int(page.photometric) == 0
            )

        source = raw

        metadata = {
            "Формат": "TIFF",
            "Тип данных": str(raw.dtype)
        }

    else:

        data = np.fromfile(
            path,
            dtype=np.uint8
        )

        raw = cv2.imdecode(
            data,
            cv2.IMREAD_UNCHANGED
        )

        if raw is None:

            raise ValueError(
                "Не удалось прочитать изображение."
            )

        if raw.ndim == 3:

            raw = cv2.cvtColor(
                raw,
                cv2.COLOR_BGR2GRAY
            )

        source = raw

        metadata = {
            "Формат": ext.upper(),
            "Тип данных": str(raw.dtype)
        }

    if raw.ndim != 2:

        raise ValueError(
            "Требуется двумерное изображение."
        )

    if not np.isfinite(source).all():

        raise ValueError(
            "Обнаружены некорректные значения."
        )

    low, high = np.percentile(
        source,
        [0.2, 99.8]
    )

    if high <= low:

        low = float(np.min(source))
        high = float(np.max(source))

    if high <= low:

        raise ValueError(
            "Нет перепадов яркости."
        )

    normalized = (
        source.astype(np.float64) - low
    ) / (high - low)

    normalized = np.clip(
        normalized,
        0,
        1
    ).astype(np.float32)

    if invert:

        normalized = 1.0 - normalized

    return raw, normalized, metadata


# ==========================================
# ПРОСМОТРЩИК
# ==========================================

class ImageView(QGraphicsView):

    position_changed = Signal(int, int)
    measured = Signal(float)
    zoom_changed = Signal(float)

    def __init__(self):

        super().__init__()

        self.canvas = QGraphicsScene(self)

        self.setScene(self.canvas)

        self.image_item = self.canvas.addPixmap(
            QPixmap()
        )

        self.measure_mode = False

        self.first_point = None

        self.measure_lines = []

        self.setMouseTracking(True)

        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )

        self.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            False
        )

    def show_image(self, array, reset=False):

        arr = np.ascontiguousarray(array)

        h, w = arr.shape

        image = QImage(
            arr.data,
            w,
            h,
            arr.strides[0],
            QImage.Format.Format_Grayscale8
        ).copy()

        self.image_item.setPixmap(
            QPixmap.fromImage(image)
        )

        self.setSceneRect(
            self.image_item.boundingRect()
        )

        if reset:

            self.fit_image()

    def fit_image(self):

        if not self.image_item.pixmap().isNull():

            self.fitInView(
                self.image_item,
                Qt.AspectRatioMode.KeepAspectRatio
            )

            self.zoom_changed.emit(
                self.transform().m11() * 100
            )

    def wheelEvent(self, event):

        factor = (
            1.2
            if event.angleDelta().y() > 0
            else 1 / 1.2
        )

        current = self.transform().m11()

        if 0.01 <= current * factor <= 64:

            self.scale(
                factor,
                factor
            )

            self.zoom_changed.emit(
                self.transform().m11() * 100
            )

        event.accept()

    def mouseMoveEvent(self, event):

        point = self.mapToScene(
            event.position().toPoint()
        )

        self.position_changed.emit(
            math.floor(point.x()),
            math.floor(point.y())
        )

        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):

        if (
            self.measure_mode
            and event.button()
            == Qt.MouseButton.LeftButton
        ):

            point = self.mapToScene(
                event.position().toPoint()
            )

            if not (
                self.image_item.boundingRect()
                .contains(point)
            ):
                return

            if self.first_point is None:

                self.first_point = point

            else:

                p1 = self.first_point
                p2 = point

                line = (
                    p1.x(), p1.y(),
                    p2.x(), p2.y()
                )

                distance = math.hypot(
                    p2.x() - p1.x(),
                    p2.y() - p1.y()
                )

                self.draw_measurement(line)

                self.measured.emit(distance)

                self.first_point = None

            return

        if event.button() == Qt.MouseButton.RightButton:

            self.first_point = None

        super().mousePressEvent(event)

    def draw_measurement(self, line):

        pen = QPen(
            QColor("#00ffcc")
        )

        pen.setWidth(2)
        pen.setCosmetic(True)

        self.canvas.addLine(
            *line,
            pen
        )

        self.measure_lines.append(
            tuple(line)
        )

    def clear_marks(self):

        for item in list(
            self.canvas.items()
        ):

            if item != self.image_item:

                self.canvas.removeItem(item)

        self.measure_lines.clear()

        self.first_point = None


# ==========================================
# ГЛАВНОЕ ОКНО
# ==========================================

class DefectVision(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(APP_NAME)

        self.resize(1600, 950)

        self.raw = None
        self.base = None

        self.current_path = None

        self.files = []
        self.distances = []
        self.anomaly_items = []

        self.records = {}

        self.watch_folder = None
        self.file_states = {}
        self.imported = {}
        self.failed = {}

        self.render_timer = QTimer(self)

        self.render_timer.setSingleShot(True)

        self.render_timer.timeout.connect(
            self.render_image
        )

        self.build_interface()

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self.check_folder
        )

        self.timer.start(3000)

        self.shortcuts = []

        keyboard = {
            "Ctrl+O": self.open_files,
            "Ctrl+D": self.diagnostic_dialog,
            "Ctrl+P": self.export_pdf,
            "F2": self.reset_filters,
            "F3": self.analyze,
            "F4": self.view.fit_image,
            "F11": self.toggle_fullscreen
        }

        for sequence, action in keyboard.items():

            shortcut = QShortcut(
                QKeySequence(sequence),
                self
            )

            shortcut.activated.connect(action)

            self.shortcuts.append(shortcut)

        self.statusBar().showMessage(
            "Готово. Версия 1.2"
        )

    def toggle_fullscreen(self):

        if self.isFullScreen():

            self.showMaximized()

        else:

            self.showFullScreen()

    def make_button(self, text, action):

        button = QPushButton(text)

        button.clicked.connect(action)

        return button

    def build_interface(self):

        central = QWidget()

        self.setCentralWidget(central)

        main = QVBoxLayout(central)

        title = QLabel(
            "◈ DEFECTVISION NDT PRO 1.2"
            "     |     ЦИФРОВАЯ РАДИОГРАФИЯ"
        )

        title.setStyleSheet(
            "color:#38bdf8;"
            "font-size:20px;"
            "font-weight:bold;"
            "padding:6px;"
        )

        main.addWidget(title)

        toolbar = QHBoxLayout()

        buttons = [
            ("Открыть", self.open_files),
            ("Автоимпорт", self.select_folder),
            ("Стоп", self.stop_watch),
            ("Вписать", self.view_fit),
            ("Оригинал", self.reset_filters),
            ("Очистить", self.clear_marks),
            ("Анализ", self.analyze),
            ("PDF", self.export_pdf)
        ]

        for text, action in buttons:

            toolbar.addWidget(
                self.make_button(
                    text,
                    action
                )
            )

        diagnostic_button = self.make_button(
            "ДИАГНОСТИКА DCM",
            self.diagnostic_dialog
        )

        diagnostic_button.setStyleSheet(
            "background-color:#a65b00;"
            "color:white;"
            "font-weight:bold;"
            "padding:9px;"
        )

        toolbar.addWidget(
            diagnostic_button
        )

        main.addLayout(toolbar)

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        main.addWidget(splitter)

        left = QWidget()

        left_layout = QVBoxLayout(left)

        left_layout.addWidget(
            QLabel("СНИМКИ")
        )

        self.file_list = QListWidget()

        self.file_list.currentRowChanged.connect(
            self.select_image
        )

        left_layout.addWidget(
            self.file_list
        )

        card = QGroupBox(
            "Карточка соединения"
        )

        form = QFormLayout(card)

        self.joint = QLineEdit()
        self.line = QLineEdit()
        self.diameter = QLineEdit()
        self.thickness = QLineEdit()
        self.welder = QLineEdit()
        self.report_number = QLineEdit()
        self.standard = QLineEdit()

        self.card_fields = [
            self.joint,
            self.line,
            self.diameter,
            self.thickness,
            self.welder,
            self.report_number,
            self.standard
        ]

        form.addRow("Стык:", self.joint)
        form.addRow("Линия:", self.line)
        form.addRow("Ø, мм:", self.diameter)
        form.addRow("Стенка:", self.thickness)
        form.addRow("Клеймо:", self.welder)
        form.addRow("Заключение:", self.report_number)
        form.addRow("Оценка по НД:", self.standard)

        left_layout.addWidget(card)

        self.info = QPlainTextEdit()

        self.info.setReadOnly(True)

        self.info.setMaximumHeight(180)

        left_layout.addWidget(
            self.info
        )

        splitter.addWidget(left)

        self.view = ImageView()

        self.view.position_changed.connect(
            self.show_pixel
        )

        self.view.measured.connect(
            self.add_measurement
        )

        self.view.zoom_changed.connect(
            self.show_zoom
        )

        splitter.addWidget(self.view)

        scroll = QScrollArea()

        scroll.setWidgetResizable(True)

        right = QWidget()

        right_layout = QVBoxLayout(right)

        filters = QGroupBox(
            "Обработка изображения"
        )

        layout = QVBoxLayout(filters)

        self.brightness = self.add_slider(
            layout, "Яркость",
            -100, 100, 0
        )

        self.contrast = self.add_slider(
            layout, "Контраст",
            10, 400, 100
        )

        self.sharpness = self.add_slider(
            layout, "Резкость",
            0, 300, 0
        )

        self.noise = self.add_slider(
            layout, "Подавление шума",
            0, 100, 0
        )

        self.gamma = self.add_slider(
            layout, "Гамма",
            20, 300, 100
        )

        self.equalize = QComboBox()

        self.equalize.addItems([
            "Без выравнивания",
            "Выравнивание MIN",
            "Выравнивание MED",
            "Выравнивание MAX"
        ])

        self.equalize.currentIndexChanged.connect(
            self.schedule_render
        )

        layout.addWidget(
            self.equalize
        )

        self.negative = QCheckBox(
            "Негатив"
        )

        self.clahe = QCheckBox(
            "CLAHE"
        )

        for box in [
            self.negative,
            self.clahe
        ]:

            box.stateChanged.connect(
                self.schedule_render
            )

            layout.addWidget(box)

        layout.addWidget(
            self.make_button(
                "Сбросить обработку",
                self.reset_filters
            )
        )

        right_layout.addWidget(filters)

        measurement = QGroupBox(
            "Измерения"
        )

        measure_layout = QVBoxLayout(
            measurement
        )

        self.scale = QDoubleSpinBox()

        self.scale.setDecimals(6)

        self.scale.setRange(0, 100)

        self.scale.setSingleStep(0.001)

        self.scale.setSpecialValueText(
            "Нет калибровки"
        )

        measure_layout.addWidget(
            QLabel("Масштаб, мм/пиксель:")
        )

        measure_layout.addWidget(
            self.scale
        )

        self.ruler = QPushButton(
            "Линейка — 2 точки"
        )

        self.ruler.setCheckable(True)

        self.ruler.toggled.connect(
            self.toggle_ruler
        )

        measure_layout.addWidget(
            self.ruler
        )

        self.measure_text = QPlainTextEdit()

        self.measure_text.setReadOnly(True)

        self.measure_text.setMaximumHeight(
            120
        )

        measure_layout.addWidget(
            self.measure_text
        )

        self.scale.valueChanged.connect(
            self.refresh_measurements
        )

        right_layout.addWidget(
            measurement
        )

        analysis = QGroupBox(
            "Поиск неоднородностей"
        )

        analysis_layout = QVBoxLayout(
            analysis
        )

        self.threshold = QDoubleSpinBox()

        self.threshold.setRange(
            0.1, 100
        )

        self.threshold.setValue(6)

        analysis_layout.addWidget(
            QLabel("Порог, % диапазона:")
        )

        analysis_layout.addWidget(
            self.threshold
        )

        analysis_layout.addWidget(
            self.make_button(
                "Найти индикации",
                self.analyze
            )
        )

        self.result = QLabel(
            "Анализ не выполнен"
        )

        self.result.setWordWrap(True)

        analysis_layout.addWidget(
            self.result
        )

        right_layout.addWidget(
            analysis
        )

        right_layout.addWidget(
            QLabel("Описание результатов:")
        )

        self.notes = QPlainTextEdit()

        self.notes.setMinimumHeight(100)

        self.notes.setPlaceholderText(
            "Описание оператором..."
        )

        right_layout.addWidget(
            self.notes
        )

        warning = QLabel(
            "Экспериментальная версия.\n"
            "Требуется проверка специалистом."
        )

        warning.setStyleSheet(
            "color:#e5aa43;"
        )

        warning.setWordWrap(True)

        right_layout.addWidget(
            warning
        )

        right_layout.addStretch()

        scroll.setWidget(right)

        splitter.addWidget(scroll)

        splitter.setSizes([
            285, 1000, 290
        ])

        self.watch_label = QLabel(
            "Автоимпорт: выкл."
        )

        self.pixel_label = QLabel(
            "GV: —"
        )

        self.zoom_label = QLabel(
            "Масштаб: —"
        )

        self.statusBar().addPermanentWidget(
            self.pixel_label
        )

        self.statusBar().addPermanentWidget(
            self.zoom_label
        )

        self.statusBar().addPermanentWidget(
            self.watch_label
        )

    def add_slider(
        self,
        layout,
        name,
        minimum,
        maximum,
        value
    ):

        label = QLabel(
            f"{name}: {value}"
        )

        slider = QSlider(
            Qt.Orientation.Horizontal
        )

        slider.setRange(
            minimum,
            maximum
        )

        slider.setValue(value)

        slider.valueChanged.connect(
            lambda v: label.setText(
                f"{name}: {v}"
            )
        )

        slider.valueChanged.connect(
            self.schedule_render
        )

        layout.addWidget(label)
        layout.addWidget(slider)

        return slider

    # ======================================
    # ДИАГНОСТИКА
    # ======================================

    def diagnostic_dialog(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите DCM для диагностики",
            "",
            "DICOM (*.dcm *.DCM *.dicom *.diconde);;"
            "Все файлы (*.*)"
        )

        if path:

            self.save_diagnostic(path)

    def save_diagnostic(self, path):

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Куда сохранить диагностику?",
            str(
                Path.home()
                / "DefectVision_Diagnostic.txt"
            ),
            "Текстовый файл (*.txt)"
        )

        if not target:
            return

        if not target.lower().endswith(".txt"):

            target += ".txt"

        if (
            Path(target).resolve()
            == Path(path).resolve()
        ):

            QMessageBox.warning(
                self,
                APP_NAME,
                "Нельзя перезаписывать исходный снимок."
            )

            return

        try:

            QApplication.setOverrideCursor(
                Qt.CursorShape.WaitCursor
            )

            report = create_diagnostic(path)

            Path(target).write_text(
                report,
                encoding="utf-8-sig"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Ошибка диагностики",
                str(error)
            )

            return

        finally:

            QApplication.restoreOverrideCursor()

        QMessageBox.information(
            self,
            "Диагностика завершена",
            "Текстовый отчёт сохранён:\n\n"
            + target
        )

        self.statusBar().showMessage(
            "Диагностика успешно сохранена."
        )

    # ======================================
    # ОТКРЫТИЕ СНИМКОВ
    # ======================================

    def open_files(self):

        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть снимки",
            "",
            "Снимки (*.dcm *.DCM *.dicom *.diconde "
            "*.tif *.tiff *.png *.bmp *.jpg *.jpeg);;"
            "Все файлы (*.*)"
        )

        if not paths:
            return

        first = self.add_file(
            paths[0]
        )

        for path in paths[1:]:

            self.add_file(path)

        if self.file_list.currentRow() == first:

            self.select_image(first)

        else:

            self.file_list.setCurrentRow(
                first
            )

    def add_file(self, path):

        path = os.path.abspath(path)

        if path in self.files:

            return self.files.index(path)

        self.files.append(path)

        self.file_list.addItem(
            os.path.basename(path)
        )

        index = len(self.files) - 1

        self.file_list.item(
            index
        ).setToolTip(path)

        return index

    def save_current_record(self):

        if self.current_path is None:
            return

        self.records[self.current_path] = {

            "fields": [
                field.text()
                for field in self.card_fields
            ],

            "notes": self.notes.toPlainText(),

            "scale": self.scale.value(),

            "distances": list(
                self.distances
            ),

            "lines": list(
                self.view.measure_lines
            )
        }

    def restore_record(self, path):

        record = self.records.get(
            path, {}
        )

        values = record.get(
            "fields",
            [""] * len(self.card_fields)
        )

        for field, value in zip(
            self.card_fields,
            values
        ):

            field.setText(value)

        self.notes.setPlainText(
            record.get("notes", "")
        )

        self.scale.setValue(
            record.get("scale", 0)
        )

        self.distances = list(
            record.get("distances", [])
        )

        for line in record.get(
            "lines", []
        ):

            self.view.draw_measurement(
                line
            )

        self.refresh_measurements()

    def select_image(self, row):

        if row < 0 or row >= len(self.files):
            return

        self.save_current_record()

        path = self.files[row]

        self.current_path = None
        self.raw = None
        self.base = None

        self.clear_marks()

        self.view.image_item.setPixmap(
            QPixmap()
        )

        self.info.clear()
        self.notes.clear()

        self.scale.setValue(0)

        for field in self.card_fields:

            field.clear()

        self.pixel_label.setText(
            "GV: —"
        )

        self.zoom_label.setText(
            "Масштаб: —"
        )

        self.setWindowTitle(APP_NAME)

        try:

            raw, base, metadata = read_image(
                path
            )

        except Exception as error:

            self.info.setPlainText(
                "Ошибка открытия:\n"
                + str(error)
            )

            if (
                Path(path).suffix.lower()
                in DCM_FORMATS
            ):

                answer = QMessageBox.question(
                    self,
                    "Ошибка открытия DICONDE",
                    str(error)
                    + "\n\nСоздать диагностический "
                    + "TXT-файл?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes
                )

                if answer == (
                    QMessageBox.StandardButton.Yes
                ):

                    self.save_diagnostic(
                        path
                    )

            else:

                QMessageBox.warning(
                    self,
                    "Ошибка открытия",
                    str(error)
                )

            return

        self.raw = raw
        self.base = base
        self.current_path = path

        h, w = raw.shape

        details = [
            f"Матрица: {w} × {h}",
            f"Данные: {raw.dtype}",
            f"Min GV: {raw.min()}",
            f"Max GV: {raw.max()}"
        ]

        for key, value in metadata.items():

            details.append(
                f"{key}: {value}"
            )

        self.info.setPlainText(
            "\n".join(details)
        )

        self.render_image(
            reset=True
        )

        self.restore_record(path)

        self.setWindowTitle(
            f"{APP_NAME} — {Path(path).name}"
        )

        self.statusBar().showMessage(
            "Снимок открыт."
        )

    # ======================================
    # ОБРАБОТКА
    # ======================================

    def schedule_render(self, *args):

        self.render_timer.start(100)

    def render_image(self, reset=False):

        if self.base is None:
            return

        img = self.base.copy()

        noise = self.noise.value()

        if noise > 0:

            img = cv2.GaussianBlur(
                img,
                (0, 0),
                0.3 + noise / 40
            )

        mode = self.equalize.currentIndex()

        if mode > 0:

            background = cv2.blur(
                img,
                (101, 101)
            )

            strength = [
                0,
                0.3,
                0.6,
                0.9
            ][mode]

            img = (
                img
                - strength
                * (
                    background
                    - np.mean(background)
                )
            )

        img = np.clip(
            img, 0, 1
        )

        if self.clahe.isChecked():

            img16 = np.round(
                img * 65535
            ).astype(np.uint16)

            enhancer = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            img = enhancer.apply(
                img16
            ).astype(np.float32) / 65535

        sharp = (
            self.sharpness.value() / 100
        )

        if sharp > 0:

            blurred = cv2.GaussianBlur(
                img,
                (0, 0),
                1.5
            )

            img = cv2.addWeighted(
                img,
                1 + sharp,
                blurred,
                -sharp,
                0
            )

        img = np.clip(
            img, 0, 1
        )

        img = np.power(
            img,
            self.gamma.value() / 100
        )

        img = (
            (img - 0.5)
            * self.contrast.value() / 100
            + 0.5
            + self.brightness.value() / 100
        )

        img = np.clip(
            img, 0, 1
        )

        if self.negative.isChecked():

            img = 1 - img

        display = np.round(
            img * 255
        ).astype(np.uint8)

        self.view.show_image(
            display,
            reset=reset
        )

    def reset_filters(self):

        self.brightness.setValue(0)

        self.contrast.setValue(100)

        self.sharpness.setValue(0)

        self.noise.setValue(0)

        self.gamma.setValue(100)

        self.equalize.setCurrentIndex(0)

        self.negative.setChecked(False)

        self.clahe.setChecked(False)

        self.render_image()

    def view_fit(self):

        self.view.fit_image()

    def show_zoom(self, value):

        self.zoom_label.setText(
            f"Масштаб: {value:.1f}%"
        )

    def show_pixel(self, x, y):

        if self.raw is None:
            return

        h, w = self.raw.shape

        if 0 <= x < w and 0 <= y < h:

            self.pixel_label.setText(
                f"X: {x}  Y: {y}  "
                f"GV: {self.raw[y, x]}"
            )

        else:

            self.pixel_label.setText(
                "GV: —"
            )

    # ======================================
    # ИЗМЕРЕНИЯ
    # ======================================

    def toggle_ruler(self, enabled):

        self.view.measure_mode = enabled

        self.view.first_point = None

        if enabled:

            self.view.setDragMode(
                QGraphicsView.DragMode.NoDrag
            )

            self.view.setCursor(
                Qt.CursorShape.CrossCursor
            )

        else:

            self.view.setDragMode(
                QGraphicsView.DragMode.ScrollHandDrag
            )

            self.view.unsetCursor()

    def add_measurement(self, distance):

        self.distances.append(
            distance
        )

        self.refresh_measurements()

    def refresh_measurements(self, *args):

        scale = self.scale.value()

        lines = []

        for number, distance in enumerate(
            self.distances, 1
        ):

            text = (
                f"№{number}: {distance:.2f} px"
            )

            if scale > 0:

                text += (
                    f" / {distance * scale:.3f} мм"
                )

            lines.append(text)

        self.measure_text.setPlainText(
            "\n".join(lines)
        )

    def clear_marks(self):

        self.view.clear_marks()

        self.distances.clear()

        self.anomaly_items.clear()

        self.measure_text.clear()

        self.result.setText(
            "Анализ не выполнен"
        )

    # ======================================
    # ПОИСК ИНДИКАЦИЙ
    # ======================================

    def analyze(self):

        if self.raw is None:

            QMessageBox.information(
                self,
                APP_NAME,
                "Сначала откройте снимок."
            )

            return

        for item in self.anomaly_items:

            self.view.canvas.removeItem(
                item
            )

        self.anomaly_items.clear()

        try:

            arr = self.raw.astype(
                np.float64
            )

            background = cv2.blur(
                arr,
                (51, 51)
            )

            difference = np.abs(
                arr - background
            )

            value_range = (
                float(arr.max())
                - float(arr.min())
            )

            threshold = (
                value_range
                * self.threshold.value()
                / 100
            )

            mask = (
                difference > threshold
            ).astype(np.uint8)

            count, labels, stats, centers = (
                cv2.connectedComponentsWithStats(
                    mask
                )
            )

            objects = []

            for index in range(1, count):

                x, y, w, h, area = (
                    stats[index]
                )

                if 15 <= area <= 15000:

                    objects.append(
                        (
                            int(area),
                            int(x),
                            int(y),
                            int(w),
                            int(h)
                        )
                    )

            objects.sort(
                reverse=True
            )

            pen = QPen(
                QColor("#ff5050")
            )

            pen.setWidth(2)
            pen.setCosmetic(True)

            for area, x, y, w, h in objects[:300]:

                item = self.view.canvas.addRect(
                    x, y, w, h, pen
                )

                self.anomaly_items.append(
                    item
                )

            self.result.setText(
                f"Контрастных областей: {len(objects)}.\n"
                f"Отображено: {min(300, len(objects))}.\n"
                "Требуется проверка специалистом."
            )

        except Exception as error:

            QMessageBox.warning(
                self,
                "Ошибка анализа",
                str(error)
            )

    # ======================================
    # АВТОИМПОРТ
    # ======================================

    def select_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку экспорта Дисофт64"
        )

        if not folder:
            return

        self.watch_folder = folder

        self.file_states.clear()

        self.imported.clear()

        self.failed.clear()

        self.watch_label.setText(
            "Автоимпорт: ВКЛ"
        )

        self.watch_label.setToolTip(
            folder
        )

        self.check_folder()

    def stop_watch(self):

        self.watch_folder = None

        self.watch_label.setText(
            "Автоимпорт: выключен"
        )

    def check_folder(self):

        if not self.watch_folder:
            return

        try:

            folder = Path(
                self.watch_folder
            )

            for path in folder.iterdir():

                if not path.is_file():
                    continue

                if path.suffix.lower() not in FORMATS:
                    continue

                key = str(
                    path.resolve()
                )

                stat = path.stat()

                signature = (
                    stat.st_size,
                    stat.st_mtime_ns
                )

                if signature[0] == 0:
                    continue

                if (
                    self.imported.get(key)
                    == signature
                ):
                    continue

                if (
                    self.failed.get(key)
                    == signature
                ):
                    continue

                previous = self.file_states.get(
                    key
                )

                self.file_states[key] = signature

                if previous != signature:
                    continue

                try:

                    read_image(key)

                    after = path.stat()

                    if signature != (
                        after.st_size,
                        after.st_mtime_ns
                    ):
                        continue

                    index = self.add_file(key)

                    self.imported[key] = signature

                    if self.current_path is None:

                        self.file_list.setCurrentRow(
                            index
                        )

                    self.statusBar().showMessage(
                        f"Импортирован: {path.name}"
                    )

                except Exception:

                    self.failed[key] = signature

                    self.add_file(key)

                    self.statusBar().showMessage(
                        "Ошибка чтения: "
                        + path.name
                        + ". Доступна диагностика."
                    )

        except OSError as error:

            self.statusBar().showMessage(
                f"Папка недоступна: {error}"
            )

    # ======================================
    # ПРЕДВАРИТЕЛЬНОЕ ЗАКЛЮЧЕНИЕ
    # ======================================

    def export_pdf(self):

        if self.current_path is None:

            QMessageBox.information(
                self,
                APP_NAME,
                "Сначала откройте снимок."
            )

            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить проект заключения",
            "Заключение_РК.pdf",
            "PDF (*.pdf)"
        )

        if not path:
            return

        if not path.lower().endswith(
            ".pdf"
        ):

            path += ".pdf"

        def esc(value):

            return html.escape(
                str(value)
            ).replace(
                "\n", "<br>"
            )

        fields = [
            (
                "Дата",
                datetime.now().strftime(
                    "%d.%m.%Y"
                )
            ),
            (
                "Номер заключения",
                self.report_number.text()
            ),
            (
                "Линия трубопровода",
                self.line.text()
            ),
            (
                "Номер соединения",
                self.joint.text()
            ),
            (
                "Диаметр",
                self.diameter.text()
            ),
            (
                "Толщина стенки",
                self.thickness.text()
            ),
            (
                "Клеймо сварщика",
                self.welder.text()
            ),
            (
                "Оценка по НД",
                self.standard.text()
            ),
            (
                "Снимок",
                Path(self.current_path).name
            ),
            (
                "Калибровка",
                (
                    f"{self.scale.value():.6f} мм/px"
                    if self.scale.value() > 0
                    else "Не задана"
                )
            ),
            (
                "Измерения",
                self.measure_text.toPlainText()
            ),
            (
                "Экспериментальный поиск",
                self.result.text()
            ),
            (
                "Описание оператором",
                self.notes.toPlainText()
            )
        ]

        rows = ""

        for name, value in fields:

            rows += (
                "<tr>"
                f"<td><b>{esc(name)}</b></td>"
                f"<td>{esc(value)}</td>"
                "</tr>"
            )

        try:

            document = QTextDocument()

            document.setHtml(
                f"""
                <h2>ПРОЕКТ ЗАКЛЮЧЕНИЯ</h2>

                <h3>
                Радиографический контроль
                сварных соединений
                </h3>

                <p>DefectVision NDT PRO 1.2</p>

                <table border="1"
                       cellspacing="0"
                       cellpadding="6"
                       width="100%">
                    {rows}
                </table>

                <p>
                Автоматически выделенные области
                не являются подтверждёнными дефектами.
                </p>

                <p>
                Автоматическая нормативная оценка
                не выполнялась.
                </p>

                <p>
                Решение специалиста:
                ____________________________
                </p>

                <p>
                Контроль произвёл:
                ____________________________
                </p>

                <p>
                Заключение выдал:
                ____________________________
                </p>

                <p>
                Подпись: ____________________
                </p>
                """
            )

            writer = QPdfWriter(path)

            writer.setResolution(96)

            document.print_(writer)

            del writer

            if (
                not Path(path).exists()
                or Path(path).stat().st_size == 0
            ):

                raise OSError(
                    "PDF не был записан."
                )

            QMessageBox.information(
                self,
                APP_NAME,
                "Проект заключения сохранён."
            )

        except Exception as error:

            QMessageBox.warning(
                self,
                "Ошибка сохранения PDF",
                str(error)
            )


# ==========================================
# ЗАПУСК ПРОГРАММЫ
# ==========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    app.setStyle("Fusion")

    app.setStyleSheet(STYLE)

    window = DefectVision()

    window.showMaximized()

    sys.exit(app.exec())
