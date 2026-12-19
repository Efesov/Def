import sys
import os
import math
import html
from pathlib import Path

import cv2
import numpy as np
import pydicom
import tifffile

from PySide6.QtCore import Qt, QTimer, Signal, QSettings
from PySide6.QtGui import (
    QImage, QPixmap, QPen, QColor,
    QPainter, QTextDocument, QPdfWriter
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


APP_NAME = "DefectVision NDT PRO 1.0"

FORMATS = {
    ".dcm", ".dicom", ".diconde",
    ".tif", ".tiff", ".png",
    ".bmp", ".jpg", ".jpeg"
}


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


def read_image(path):

    ext = Path(path).suffix.lower()

    metadata = {}
    invert = False

    if ext in {".dcm", ".dicom", ".diconde"}:

        ds = pydicom.dcmread(path)

        if int(getattr(ds, "SamplesPerPixel", 1)) != 1:
            raise ValueError(
                "Требуется монохромный DICOM."
            )

        if int(getattr(ds, "NumberOfFrames", 1)) != 1:
            raise ValueError(
                "Многокадровые DICOM пока не поддерживаются."
            )

                pixel_tags = (
            "PixelData",
            "FloatPixelData",
            "DoubleFloatPixelData"
        )

        if not any(tag in ds for tag in pixel_tags):

            report = []

            report.append(
                "DEFECTVISION NDT PRO — диагностика DICONDE"
            )

            report.append(
                "Размер файла: "
                f"{os.path.getsize(path) / 1048576:.3f} МБ"
            )

            report.append(
                "Строки: "
                f"{getattr(ds, 'Rows', 'нет')}"
            )

            report.append(
                "Столбцы: "
                f"{getattr(ds, 'Columns', 'нет')}"
            )

            report.append(
                "Разрядность: "
                f"{getattr(ds, 'BitsAllocated', 'нет')}"
            )

            report.append(
                "Кадров: "
                f"{getattr(ds, 'NumberOfFrames', 'не указан')}"
            )

            report.append(
                "SOP Class UID: "
                f"{getattr(ds, 'SOPClassUID', 'нет')}"
            )

            report.append(
                "Transfer Syntax UID: "
                f"{getattr(ds.file_meta, 'TransferSyntaxUID', 'нет')}"
            )

            report.append("")
            report.append("СТРУКТУРА ТЕГОВ:")
            report.append("")

            def inspect_dataset(dataset, level=0):

                if level > 12:
                    return

                for elem in dataset:

                    prefix = "  " * level

                    line = (
                        f"{prefix}{elem.tag} "
                        f"VR={elem.VR} "
                        f"{elem.name}"
                    )

                    if elem.VR == "SQ":

                        report.append(
                            line +
                            f" — элементов: {len(elem.value)}"
                        )

                        for child in elem.value:
                            inspect_dataset(
                                child, level + 1
                            )

                    elif isinstance(
                        elem.value,
                        (bytes, bytearray)
                    ):

                        report.append(
                            line +
                            f" — {len(elem.value)} байт"
                        )

                    else:

                        report.append(line)

            inspect_dataset(ds)

            diagnostic_path = (
                Path.home()
                / "DefectVision_Diagnostic.txt"
            )

            diagnostic_path.write_text(
                "\n".join(report),
                encoding="utf-8"
            )

            raise ValueError(
                "Стандартные пиксельные данные "
                "не обнаружены.\n\n"
                "Создан диагностический отчёт:\n"
                f"{diagnostic_path}\n\n"
                "Требуется проверка формата DICONDE."
            )

        raw = ds.pixel_array.copy()

        photo = str(
            getattr(ds, "PhotometricInterpretation", "")
        )

        if photo not in {"MONOCHROME1", "MONOCHROME2"}:
            raise ValueError(
                "Неподдерживаемое представление DICOM."
            )

        invert = photo == "MONOCHROME1"

        from pydicom.pixels import apply_modality_lut

        source = apply_modality_lut(raw, ds)

        metadata = {
            "Формат": "DICOM / DICONDE",
            "Производитель": str(
                getattr(ds, "Manufacturer", "—")
            ),
            "Модель": str(
                getattr(ds, "ManufacturerModelName", "—")
            ),
            "Разрядность": str(
                getattr(ds, "BitsStored", "—")
            ),
            "PixelSpacing": str(
                getattr(ds, "PixelSpacing", "—")
            ),
            "ImagerPixelSpacing": str(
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

        data = np.fromfile(path, dtype=np.uint8)

        raw = cv2.imdecode(
            data, cv2.IMREAD_UNCHANGED
        )

        if raw is None:
            raise ValueError(
                "Не удалось прочитать изображение."
            )

        if raw.ndim == 3:
            raw = cv2.cvtColor(
                raw, cv2.COLOR_BGR2GRAY
            )

        source = raw

        metadata = {
            "Формат": ext.upper(),
            "Тип данных": str(raw.dtype)
        }

    if raw.ndim != 2:
        raise ValueError(
            "Требуется двумерное монохромное изображение."
        )

    if not np.isfinite(source).all():
        raise ValueError(
            "Обнаружены некорректные значения пикселей."
        )

    low, high = np.percentile(
        source, [0.2, 99.8]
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
        normalized, 0, 1
    ).astype(np.float32)

    if invert:
        normalized = 1.0 - normalized

    return raw, normalized, metadata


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
            1.2 if event.angleDelta().y() > 0
            else 1 / 1.2
        )

        current = self.transform().m11()

        if 0.01 <= current * factor <= 64:

            self.scale(factor, factor)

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
            and event.button() == Qt.MouseButton.LeftButton
        ):

            point = self.mapToScene(
                event.position().toPoint()
            )

            if not self.image_item.boundingRect().contains(
                point
            ):
                return

            if self.first_point is None:

                self.first_point = point

            else:

                p1 = self.first_point
                p2 = point

                distance = math.hypot(
                    p2.x() - p1.x(),
                    p2.y() - p1.y()
                )

                pen = QPen(
                    QColor("#00ffcc")
                )

                pen.setWidth(2)
                pen.setCosmetic(True)

                self.canvas.addLine(
                    p1.x(), p1.y(),
                    p2.x(), p2.y(),
                    pen
                )

                self.measured.emit(distance)

                self.first_point = None

            return

        super().mousePressEvent(event)

    def clear_marks(self):

        for item in list(self.canvas.items()):

            if item != self.image_item:
                self.canvas.removeItem(item)

        self.first_point = None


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

        self.watch_folder = None
        self.file_states = {}
        self.imported = {}
        self.failed = {}

        self.settings = QSettings(
            "DefectVision", "NDT"
        )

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

        self.statusBar().showMessage(
            "Готово. Откройте радиографический снимок."
        )

    def make_button(self, text, action):

        button = QPushButton(text)
        button.clicked.connect(action)

        return button

    def build_interface(self):

        central = QWidget()

        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        title = QLabel(
            "◈  DEFECTVISION NDT PRO"
            "     |     DIGITAL RADIOGRAPHY"
        )

        title.setStyleSheet(
            "color:#38bdf8;"
            "font-size:21px;"
            "font-weight:bold;"
            "padding:8px;"
        )

        main_layout.addWidget(title)

        toolbar = QHBoxLayout()

        tools = [
            ("Открыть снимок", self.open_files),
            ("Автоимпорт", self.select_folder),
            ("Остановить импорт", self.stop_watch),
            ("Вписать", self.fit_image),
            ("Оригинал", self.reset_filters),
            ("Очистить отметки", self.clear_marks),
            ("Анализ", self.analyze),
            ("Заключение PDF", self.export_pdf)
        ]

        for text, action in tools:
            toolbar.addWidget(
                self.make_button(text, action)
            )

        main_layout.addLayout(toolbar)

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        main_layout.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)

        left_layout.addWidget(
            QLabel("СНИМКИ")
        )

        self.file_list = QListWidget()

        self.file_list.currentRowChanged.connect(
            self.select_image
        )

        left_layout.addWidget(self.file_list)

        card = QGroupBox("Карточка соединения")

        form = QFormLayout(card)

        self.joint = QLineEdit()
        self.line = QLineEdit()
        self.diameter = QLineEdit()
        self.thickness = QLineEdit()
        self.welder = QLineEdit()
        self.report_number = QLineEdit()
        self.standard = QLineEdit()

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
        self.info.setMaximumHeight(165)

        left_layout.addWidget(self.info)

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

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)

        right = QWidget()
        right_layout = QVBoxLayout(right)

        filters = QGroupBox("Обработка изображения")

        filter_layout = QVBoxLayout(filters)

        self.brightness = self.add_slider(
            filter_layout,
            "Яркость",
            -100, 100, 0
        )

        self.contrast = self.add_slider(
            filter_layout,
            "Контраст",
            10, 400, 100
        )

        self.sharpness = self.add_slider(
            filter_layout,
            "Резкость",
            0, 300, 0
        )

        self.noise = self.add_slider(
            filter_layout,
            "Подавление шума",
            0, 100, 0
        )

        self.gamma = self.add_slider(
            filter_layout,
            "Гамма",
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

        filter_layout.addWidget(
            self.equalize
        )

        self.negative = QCheckBox("Негатив")
        self.clahe = QCheckBox("CLAHE")

        for box in [self.negative, self.clahe]:

            box.stateChanged.connect(
                self.schedule_render
            )

            filter_layout.addWidget(box)

        filter_layout.addWidget(
            self.make_button(
                "Сбросить обработку",
                self.reset_filters
            )
        )

        right_layout.addWidget(filters)

        measurement = QGroupBox("Измерения")

        measure_layout = QVBoxLayout(measurement)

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

        measure_layout.addWidget(self.scale)

        self.ruler = QPushButton(
            "Линейка — выберите 2 точки"
        )

        self.ruler.setCheckable(True)

        self.ruler.toggled.connect(
            self.toggle_ruler
        )

        measure_layout.addWidget(self.ruler)

        self.measure_text = QPlainTextEdit()
        self.measure_text.setReadOnly(True)
        self.measure_text.setMaximumHeight(130)

        measure_layout.addWidget(
            self.measure_text
        )

        self.scale.valueChanged.connect(
            self.refresh_measurements
        )

        right_layout.addWidget(measurement)

        analysis_box = QGroupBox(
            "Поиск неоднородностей"
        )

        analysis_layout = QVBoxLayout(
            analysis_box
        )

        self.threshold = QDoubleSpinBox()

        self.threshold.setRange(0.1, 100)
        self.threshold.setValue(6.0)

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

        right_layout.addWidget(analysis_box)

        right_layout.addWidget(
            QLabel("Описание результатов оператором:")
        )

        self.notes = QPlainTextEdit()

        self.notes.setPlaceholderText(
            "Введите описание индикаций..."
        )

        self.notes.setMinimumHeight(100)

        right_layout.addWidget(self.notes)

        right_layout.addStretch()

        right_scroll.setWidget(right)

        splitter.addWidget(right_scroll)

        splitter.setSizes([290, 1000, 290])

        self.watch_label = QLabel(
            "Автоимпорт: выключен"
        )

        self.pixel_label = QLabel("GV: —")
        self.zoom_label = QLabel("Масштаб: —")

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
        self, layout, name,
        minimum, maximum, value
    ):

        label = QLabel(f"{name}: {value}")

        slider = QSlider(
            Qt.Orientation.Horizontal
        )

        slider.setRange(minimum, maximum)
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

    def schedule_render(self, *args):

        self.render_timer.start(100)

    def open_files(self):

        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть радиографические снимки",
            "",
            "Снимки (*.dcm *.DCM *.dicom *.diconde "
            "*.tif *.tiff *.png *.bmp *.jpg *.jpeg);;"
            "Все файлы (*.*)"
        )

        if paths:

            first = self.add_file(paths[0])

            for path in paths[1:]:
                self.add_file(path)

            self.file_list.setCurrentRow(first)

    def add_file(self, path):

        path = os.path.abspath(path)

        if path in self.files:
            return self.files.index(path)

        self.files.append(path)

        self.file_list.addItem(
            os.path.basename(path)
        )

        index = len(self.files) - 1

        self.file_list.item(index).setToolTip(
            path
        )

        return index

    def select_image(self, row):

        if row < 0 or row >= len(self.files):
            return

        path = self.files[row]

        try:

            raw, base, metadata = read_image(path)

        except Exception as error:

            self.raw = None
            self.base = None
            self.current_path = None

            self.view.image_item.setPixmap(
                QPixmap()
            )

            self.clear_marks()

            QMessageBox.warning(
                self,
                "Ошибка открытия",
                str(error)
            )

            return

        self.raw = raw
        self.base = base
        self.current_path = path

        self.clear_marks()

        self.scale.setValue(0)

        self.notes.clear()

        for field in [
            self.joint,
            self.line,
            self.diameter,
            self.thickness,
            self.welder,
            self.report_number,
            self.standard
        ]:
            field.clear()

        h, w = raw.shape

        details = [
            f"Матрица: {w} × {h}",
            f"Данные: {raw.dtype}",
            f"Min GV: {raw.min()}",
            f"Max GV: {raw.max()}"
        ]

        for key, value in metadata.items():
            details.append(f"{key}: {value}")

        self.info.setPlainText(
            "\n".join(details)
        )

        self.render_image(reset=True)

        self.setWindowTitle(
            f"{APP_NAME} — {Path(path).name}"
        )

        self.statusBar().showMessage(
            f"Открыт: {Path(path).name}"
        )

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

            strength = [0, 0.3, 0.6, 0.9][mode]

            img = (
                img
                - strength * (
                    background - np.mean(background)
                )
            )

        img = np.clip(img, 0, 1)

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

        sharp = self.sharpness.value() / 100

        if sharp > 0:

            blurred = cv2.GaussianBlur(
                img, (0, 0), 1.5
            )

            img = cv2.addWeighted(
                img,
                1 + sharp,
                blurred,
                -sharp,
                0
            )

        img = np.clip(img, 0, 1)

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

        img = np.clip(img, 0, 1)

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

    def fit_image(self):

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
                f"X: {x}   Y: {y}   "
                f"GV: {self.raw[y, x]}"
            )

        else:

            self.pixel_label.setText("GV: —")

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

        self.distances.append(distance)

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

    def analyze(self):

        if self.raw is None:
            return

        for item in self.anomaly_items:

            if item.scene() is not None:
                self.view.canvas.removeItem(item)

        self.anomaly_items.clear()

        arr = self.raw.astype(np.float64)

        background = cv2.blur(
            arr, (51, 51)
        )

        difference = np.abs(
            arr - background
        )

        value_range = (
            float(arr.max()) - float(arr.min())
        )

        threshold = (
            value_range
            * self.threshold.value() / 100
        )

        mask = (
            difference > threshold
        ).astype(np.uint8)

        count, labels, stats, centers = (
            cv2.connectedComponentsWithStats(mask)
        )

        objects = []

        for index in range(1, count):

            x, y, w, h, area = stats[index]

            if 15 <= area <= 15000:

                objects.append(
                    (int(area), int(x), int(y),
                     int(w), int(h))
                )

        objects.sort(reverse=True)

        pen = QPen(
            QColor("#ff5050")
        )

        pen.setWidth(2)
        pen.setCosmetic(True)

        for area, x, y, w, h in objects[:300]:

            item = self.view.canvas.addRect(
                x, y, w, h, pen
            )

            self.anomaly_items.append(item)

        self.result.setText(
            f"Контрастных областей: {len(objects)}.\n"
            f"Отображено: {min(300, len(objects))}.\n"
            "Требуется проверка оператором."
        )

    def select_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку экспорта Дисофт64"
        )

        if folder:

            self.watch_folder = folder

            self.file_states.clear()
            self.imported.clear()
            self.failed.clear()

            self.watch_label.setText(
                "Автоимпорт: включён"
            )

            self.watch_label.setToolTip(folder)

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

            folder = Path(self.watch_folder)

            for path in folder.iterdir():

                if not path.is_file():
                    continue

                if path.suffix.lower() not in FORMATS:
                    continue

                key = str(path.resolve())

                stat = path.stat()

                signature = (
                    stat.st_size,
                    stat.st_mtime_ns
                )

                if signature[0] == 0:
                    continue

                if self.imported.get(key) == signature:
                    continue

                if self.failed.get(key) == signature:
                    continue

                previous = self.file_states.get(key)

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
                        f"Импортирован снимок: {path.name}"
                    )

                except Exception:

                    self.failed[key] = signature

                    self.statusBar().showMessage(
                        f"Ошибка чтения: {path.name}"
                    )

        except OSError as error:

            self.statusBar().showMessage(
                f"Папка недоступна: {error}"
            )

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

        if not path.lower().endswith(".pdf"):
            path += ".pdf"

        def esc(value):

            return html.escape(
                str(value)
            ).replace("\n", "<br>")

        fields = [
            ("Номер заключения",
             self.report_number.text()),

            ("Линия трубопровода",
             self.line.text()),

            ("Сварное соединение",
             self.joint.text()),

            ("Диаметр, мм",
             self.diameter.text()),

            ("Толщина стенки, мм",
             self.thickness.text()),

            ("Клеймо сварщика",
             self.welder.text()),

            ("Норматив оценки",
             self.standard.text()),

            ("Исходный снимок",
             Path(self.current_path).name),

            ("Масштаб",
             f"{self.scale.value():.6f} мм/px"
             if self.scale.value() > 0
             else "Не задан"),

            ("Измерения",
             self.measure_text.toPlainText()),

            ("Результат поиска",
             self.result.text()),

            ("Описание оператора",
             self.notes.toPlainText())
        ]

        rows = ""

        for name, value in fields:

            rows += (
                "<tr>"
                f"<td><b>{esc(name)}</b></td>"
                f"<td>{esc(value)}</td>"
                "</tr>"
            )

        document = QTextDocument()

        document.setHtml(
            f"""
            <h2>ПРОЕКТ ЗАКЛЮЧЕНИЯ</h2>
            <h3>Радиографический контроль</h3>

            <p><b>DefectVision NDT PRO</b></p>

            <table border="1"
                   cellspacing="0"
                   cellpadding="6"
                   width="100%">
                {rows}
            </table>

            <p>
            Автоматически найденные области
            не являются подтверждёнными дефектами.
            </p>

            <p>
            Нормативная оценка автоматически
            не выполнялась.
            </p>

            <p>
            Решение специалиста: ________________
            </p>

            <p>
            Дефектоскопист: _____________________
            </p>

            <p>
            Подпись: __________ Дата: __________
            </p>
            """
        )

        writer = QPdfWriter(path)
        writer.setResolution(96)

        document.print_(writer)

        QMessageBox.information(
            self,
            APP_NAME,
            "Проект заключения сохранён."
        )


if __name__ == "__main__":

    app = QApplication(sys.argv)

    app.setStyle("Fusion")

    app.setStyleSheet(STYLE)

    window = DefectVision()

    window.showMaximized()

    sys.exit(app.exec())
