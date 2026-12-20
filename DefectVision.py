import sys
import os
import math
import mmap
import struct
import json
import html
import hashlib
import traceback
import shutil

from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pydicom
import tifffile

from PySide6.QtCore import (
    Qt,
    QTimer,
    Signal,
    QStandardPaths,
    QSize,
    QRectF,
    QEvent,
    QPointF,
)

from PySide6.QtGui import (
    QImage,
    QPixmap,
    QColor,
    QPen,
    QPainter,
    QShortcut,
    QKeySequence,
    QTextDocument,
    QPdfWriter,
    QIcon,
)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFormLayout,
    QPushButton,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QListView,
    QFileDialog,
    QGraphicsView,
    QGraphicsScene,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QGroupBox,
    QScrollArea,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
    QProgressDialog,
    QAbstractSpinBox,
)


APP_NAME = "DefectVision NDT PRO 1.4"

DCM_FORMATS = {
    ".dcm",
    ".dicom",
    ".diconde",
}

FORMATS = DCM_FORMATS | {
    ".tif",
    ".tiff",
    ".png",
    ".bmp",
    ".jpg",
    ".jpeg",
}

MAX_EXPOSURES = 30
MAX_PIXELS = 40000000
MAX_META = 2 * 1024 * 1024

EXPLICIT_LE = "1.2.840.10008.1.2.1"

LONG_VR = {
    "OB", "OD", "OF", "OL", "OV",
    "OW", "SQ", "SV", "UC", "UN",
    "UR", "UT", "UV",
}

VALID_VR = {
    "AE", "AS", "AT", "CS", "DA",
    "DS", "DT", "FD", "FL", "IS",
    "LO", "LT", "OB", "OD", "OF",
    "OL", "OV", "OW", "PN", "SH",
    "SL", "SQ", "SS", "ST", "SV",
    "TM", "UC", "UI", "UL", "UN",
    "UR", "US", "UT", "UV",
}

ITEM = (0xFFFE, 0xE000)
ITEM_END = (0xFFFE, 0xE00D)
SEQ_END = (0xFFFE, 0xE0DD)

GRAY_SEQUENCE = (0x2020, 0x0110)
PIXEL_DATA = (0x7FE0, 0x0010)

MODES = [
    "Оригинал / окно",
    "Выравнивание MIN",
    "Выравнивание MED",
    "Выравнивание MAX",
    "Высокая энергия",
    "Выравнивание PRO",
    "AUTO РК",
    "MAX II",
    "Высокая энергия II",
    "PRO MultiScale",
    "WELD — сварной шов",
    "IQI — эталон",
]

DEFAULT_SETTINGS = {
    "gamma": 128,
    "shift": 1900,
    "width": 4500,
    "sharp": 0,
    "noise": 0,
    "local": 0,
    "fine": 100,
    "medium": 100,
    "halo": 50,
    "background": 90,
    "mode": 0,
    "negative": False,
    "flip_v": False,
    "flip_h": False,
    "rotation": 0,
}

# mode, gamma, shift, width, sharp, noise, local

PROFILES = {
    "Оригинал": (0, 128, 1900, 4500, 0, 0, 0),
    "AUTO РК": (6, 128, 1900, 4400, 12, 8, 10),
    "MAX": (3, 128, 1900, 4500, 15, 5, 5),
    "Энергия": (4, 128, 1900, 4500, 20, 10, 10),
    "PRO": (5, 128, 1900, 4500, 15, 10, 12),
    "MAX II": (7, 105, 2100, 3600, 30, 5, 15),
    "Энергия II": (8, 120, 1980, 3900, 22, 8, 10),
    "MultiScale": (9, 120, 1950, 3900, 20, 5, 12),
    "Малый диаметр": (3, 95, 2200, 3200, 43, 5, 20),
    "Большой диаметр": (5, 115, 1950, 3500, 30, 5, 20),
    "WELD": (10, 120, 1900, 3800, 18, 5, 10),
    "IQI": (11, 128, 1900, 4000, 10, 0, 0),
}

CARD_FIELDS = [
    ("joint", "Стык"),
    ("line", "Линия"),
    ("diameter", "Диаметр"),
    ("thickness", "Толщина"),
    ("welder", "Клеймо"),
    ("report", "Заключение"),
    ("standard", "НД контроля"),
    ("acceptance", "НД оценки"),
    ("customer", "Заказчик"),
    ("equipment", "Оборудование"),
]


# ==========================================================
# ЧТЕНИЕ DICONDE / DICOM
# ==========================================================

def file_stamp(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def tag_bytes(group, element):
    return struct.pack("<HH", group, element)


def read_element(data, pos, limit=None):
    if limit is None:
        limit = len(data)

    if pos < 0 or pos + 8 > limit:
        return None

    group, number = struct.unpack_from("<HH", data, pos)

    if group == 0xFFFE:
        vr = "ITEM"
        header = 8
        length = struct.unpack_from("<I", data, pos + 4)[0]
    else:
        vr = data[pos + 4:pos + 6].decode(
            "ascii", errors="ignore"
        )

        if vr not in VALID_VR:
            return None

        if vr in LONG_VR:
            if pos + 12 > limit:
                return None

            if data[pos + 6:pos + 8] != b"\x00\x00":
                return None

            length = struct.unpack_from(
                "<I", data, pos + 8
            )[0]
            header = 12
        else:
            length = struct.unpack_from(
                "<H", data, pos + 6
            )[0]
            header = 8

    return {
        "tag": (group, number),
        "vr": vr,
        "pos": pos,
        "start": pos + header,
        "length": length,
        "end": pos + header + length,
        "undefined": length == 0xFFFFFFFF,
    }


def element_text(data, elem):
    if not elem:
        return ""

    if (
        elem["undefined"]
        or elem["length"] > 256
        or elem["end"] > len(data)
    ):
        return ""

    return data[
        elem["start"]:elem["end"]
    ].decode(
        "ascii", errors="ignore"
    ).strip("\x00 ")


def read_spacing(value):
    if value is None:
        return None

    try:
        parts = (
            value.split("\\")
            if isinstance(value, str)
            else list(value)
        )

        values = [float(v) for v in parts]

        if (
            len(values) == 2
            and all(
                math.isfinite(v) and v > 0
                for v in values
            )
        ):
            return values
    except Exception:
        pass

    return None


def find_technical_fields(data, start, end):
    wanted = {
        (0x0018, 0x1164): ("DS", None),
        (0x0028, 0x0002): ("US", 2),
        (0x0028, 0x0004): ("CS", None),
        (0x0028, 0x0008): ("IS", None),
        (0x0028, 0x0010): ("US", 2),
        (0x0028, 0x0011): ("US", 2),
        (0x0028, 0x0030): ("DS", None),
        (0x0028, 0x0100): ("US", 2),
        (0x0028, 0x0101): ("US", 2),
        (0x0028, 0x0102): ("US", 2),
        (0x0028, 0x0103): ("US", 2),
        (0x0028, 0x1052): ("DS", None),
        (0x0028, 0x1053): ("DS", None),
        (0x0028, 0x2110): ("CS", None),
    }

    fields = {}

    for tag, spec in wanted.items():
        signature = tag_bytes(*tag)
        cursor = start
        matches = []

        while cursor < end:
            pos = data.find(signature, cursor, end)

            if pos < 0:
                break

            elem = read_element(data, pos, end)

            if (
                elem
                and not elem["undefined"]
                and elem["end"] <= end
                and elem["vr"] == spec[0]
                and elem["length"] <= 128
                and (
                    spec[1] is None
                    or elem["length"] == spec[1]
                )
            ):
                matches.append(elem)

            cursor = pos + 1

        if len(matches) > 1:
            raise ValueError(
                f"Неоднозначный технический тег "
                f"({tag[0]:04X},{tag[1]:04X})"
            )

        if matches:
            fields[tag] = matches[0]

    return fields


def build_dissoft_index(path, diagnostic):
    frames = []

    with open(path, "rb") as source:
        if os.fstat(source.fileno()).st_size < 144:
            return None

        with mmap.mmap(
            source.fileno(),
            0,
            access=mmap.ACCESS_READ,
        ) as data:

            size = len(data)

            if data[128:132] != b"DICM":
                return None

            diagnostic.append(
                f"Размер файла: {size} байт"
            )

            pos = 132
            syntax = ""
            declared_end = None
            ratio = ""

            for _ in range(2000):
                if pos + 8 > size:
                    break

                group = struct.unpack_from(
                    "<H", data, pos
                )[0]

                if group != 0x0002:
                    break

                elem = read_element(data, pos)

                if (
                    not elem
                    or elem["undefined"]
                    or elem["end"] > size
                ):
                    return None

                if elem["tag"] == (0x0002, 0x0010):
                    syntax = element_text(data, elem)

                if (
                    elem["tag"] == (0x0002, 0x0000)
                    and elem["length"] == 4
                ):
                    declared_end = (
                        elem["end"]
                        + struct.unpack_from(
                            "<I", data, elem["start"]
                        )[0]
                    )

                pos = elem["end"]

            diagnostic.append(
                f"Transfer Syntax: {syntax}"
            )

            if syntax != EXPLICIT_LE:
                return None

            if (
                declared_end is not None
                and declared_end != pos
            ):
                raise ValueError(
                    "Не совпадает граница FILE META."
                )

            sequence = None

            for _ in range(2000):
                elem = read_element(data, pos)

                if not elem:
                    break

                if elem["tag"] == GRAY_SEQUENCE:
                    if elem["vr"] != "SQ":
                        raise ValueError(
                            "Некорректный тип SQ."
                        )

                    sequence = elem
                    break

                if elem["tag"] == (0x0028, 0x2112):
                    ratio = element_text(data, elem)

                if (
                    elem["undefined"]
                    or elem["end"] > size
                ):
                    break

                pos = elem["end"]

            if sequence is None:
                return None

            diagnostic.extend([
                "Basic Grayscale Image Sequence: найдена",
                f"Тег коэффициента сжатия: {ratio or 'нет'}",
                "История сжатия не подтверждена.",
            ])

            limit = (
                size
                if sequence["undefined"]
                else sequence["end"]
            )

            if limit > size:
                raise ValueError(
                    "Последовательность выходит за файл."
                )

            pos = sequence["start"]
            closed = not sequence["undefined"]

            signature = (
                tag_bytes(*PIXEL_DATA)
                + b"OW\x00\x00"
            )

            while pos < limit:
                item = read_element(data, pos, limit)

                if not item:
                    raise ValueError(
                        f"Не читается элемент @{pos}"
                    )

                if item["tag"] == SEQ_END:
                    if not sequence["undefined"]:
                        raise ValueError(
                            "Неожиданный конец SQ."
                        )

                    if item["length"] not in (
                        0, 0xFFFFFFFF
                    ):
                        raise ValueError(
                            "Неизвестный разделитель SQ."
                        )

                    diagnostic.append(
                        f"Конец SQ @{pos}, "
                        f"LEN={item['length']}"
                    )

                    pos = item["start"]
                    closed = True
                    break

                if item["tag"] != ITEM:
                    raise ValueError(
                        f"Ожидался DICOM Item @{pos}"
                    )

                if len(frames) >= MAX_EXPOSURES:
                    raise ValueError(
                        "Более 30 экспозиций."
                    )

                item_limit = (
                    limit
                    if item["undefined"]
                    else item["end"]
                )

                if (
                    item_limit > limit
                    or item["start"] >= item_limit
                ):
                    raise ValueError(
                        "Некорректные границы Item."
                    )

                search_end = min(
                    item_limit,
                    item["start"] + MAX_META,
                )

                pixel_pos = data.find(
                    signature,
                    item["start"],
                    search_end,
                )

                if pixel_pos < 0:
                    raise ValueError(
                        "Не найден Pixel Data."
                    )

                pixel = read_element(
                    data, pixel_pos, item_limit
                )

                if (
                    not pixel
                    or pixel["undefined"]
                    or pixel["end"] > item_limit
                    or pixel["length"] <= 0
                ):
                    raise ValueError(
                        "Неверные границы Pixel Data."
                    )

                if item["undefined"]:
                    delimiter = read_element(
                        data,
                        pixel["end"],
                        item_limit,
                    )

                    if (
                        not delimiter
                        or delimiter["tag"] != ITEM_END
                        or delimiter["length"]
                        not in (0, 0xFFFFFFFF)
                    ):
                        raise ValueError(
                            "Не подтверждён конец Item."
                        )

                    next_pos = delimiter["start"]

                    next_elem = read_element(
                        data, next_pos, limit
                    )

                    if not (
                        next_elem
                        and next_elem["tag"]
                        in (ITEM, SEQ_END)
                    ):
                        if not (
                            next_pos == limit
                            and not sequence["undefined"]
                        ):
                            raise ValueError(
                                "Не подтверждена граница "
                                "следующей экспозиции."
                            )
                else:
                    if pixel["end"] != item_limit:
                        raise ValueError(
                            "Лишние данные после Pixel Data."
                        )

                    next_pos = item_limit

                fields = find_technical_fields(
                    data,
                    item["start"],
                    pixel["pos"],
                )

                def us(number):
                    field = fields.get(
                        (0x0028, number)
                    )

                    if not field:
                        raise ValueError(
                            f"Нет тега (0028,{number:04X})."
                        )

                    return struct.unpack_from(
                        "<H", data, field["start"]
                    )[0]

                def text(number):
                    return element_text(
                        data,
                        fields.get((0x0028, number)),
                    )

                rows = us(0x0010)
                cols = us(0x0011)
                photo = text(0x0004)

                if (
                    rows <= 0
                    or cols <= 0
                    or rows * cols > MAX_PIXELS
                ):
                    raise ValueError(
                        "Некорректное разрешение."
                    )

                if (
                    us(0x0100) != 16
                    or us(0x0101) != 16
                    or us(0x0102) != 15
                    or us(0x0103) != 0
                    or us(0x0002) != 1
                    or int(text(0x0008) or "1") != 1
                ):
                    raise ValueError(
                        "Ожидалось однокадровое "
                        "изображение uint16."
                    )

                if photo not in (
                    "MONOCHROME1",
                    "MONOCHROME2",
                ):
                    raise ValueError(
                        "Неизвестная фотометрия."
                    )

                if pixel["length"] != rows * cols * 2:
                    raise ValueError(
                        "Размер Pixel Data не совпадает "
                        "с разрешением."
                    )

                spacing = read_spacing(
                    text(0x0030)
                )

                detector = read_spacing(
                    element_text(
                        data,
                        fields.get((0x0018, 0x1164)),
                    )
                )

                frame = {
                    "kind": "dissoft",
                    "width": cols,
                    "height": rows,
                    "offset": pixel["start"],
                    "length": pixel["length"],
                    "photo": photo,
                    "spacing": spacing,
                    "detector": detector,
                    "bits": 16,
                    "ratio": ratio,
                    "slope": text(0x1053),
                    "intercept": text(0x1052),
                    "lossy": text(0x2110),
                }

                frames.append(frame)

                diagnostic.extend([
                    "",
                    f"Экспозиция №{len(frames)}",
                    f"Размер: {cols} x {rows}",
                    f"Фотометрия: {photo}",
                    f"Pixel Data: {pixel['start']}",
                    f"Конец массива: {pixel['end']}",
                    f"Байт: {pixel['length']}",
                    f"Pixel Spacing: {spacing}",
                    f"Imager Pixel Spacing: {detector}",
                    f"Rescale Slope: {frame['slope'] or 'нет'}",
                    f"Rescale Intercept: "
                    f"{frame['intercept'] or 'нет'}",
                    f"Lossy Compression: "
                    f"{frame['lossy'] or 'нет данных'}",
                ])

                pos = next_pos

            if not closed:
                raise ValueError(
                    "Последовательность не завершена."
                )

            if not frames:
                raise ValueError(
                    "Нет экспозиций."
                )

            diagnostic.extend([
                "",
                f"Экспозиций: {len(frames)}",
                f"Неинтерпретированный остаток: "
                f"{size - pos} байт",
                "Режим: проверочное чтение Дисофт64.",
                "Вложенные служебные SQ "
                "полностью не интерпретированы.",
            ])

    return frames


def build_index(path, diagnostic):
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in DCM_FORMATS:
        frames = build_dissoft_index(
            path, diagnostic
        )

        if frames is not None:
            return frames

        ds = pydicom.dcmread(
            path,
            stop_before_pixels=True,
        )

        rows = int(getattr(ds, "Rows", 0))
        cols = int(getattr(ds, "Columns", 0))
        count = int(
            getattr(ds, "NumberOfFrames", 1)
        )

        samples = int(
            getattr(ds, "SamplesPerPixel", 1)
        )

        photo = str(
            getattr(
                ds,
                "PhotometricInterpretation",
                "",
            )
        )

        if not (
            rows > 0
            and cols > 0
            and rows * cols <= MAX_PIXELS
            and 1 <= count <= MAX_EXPOSURES
            and samples == 1
            and photo in (
                "MONOCHROME1",
                "MONOCHROME2",
            )
        ):
            raise ValueError(
                "Структура стандартного DICOM "
                "не поддерживается."
            )

        diagnostic.append(
            f"Стандартный DICOM: {count} кадров"
        )

        return [
            {
                "kind": "dicom",
                "index": i,
                "width": cols,
                "height": rows,
                "photo": photo,
                "spacing": read_spacing(
                    getattr(ds, "PixelSpacing", None)
                ),
                "detector": read_spacing(
                    getattr(
                        ds,
                        "ImagerPixelSpacing",
                        None,
                    )
                ),
                "bits": int(
                    getattr(ds, "BitsStored", 16)
                ),
                "ratio": str(
                    getattr(
                        ds,
                        "LossyImageCompressionRatio",
                        "",
                    )
                ),
            }
            for i in range(count)
        ]

    if suffix in (".tif", ".tiff"):
        frames = []

        with tifffile.TiffFile(path) as tif:
            if not (
                1 <= len(tif.pages)
                <= MAX_EXPOSURES
            ):
                raise ValueError(
                    "Недопустимое число страниц TIFF."
                )

            for i, page in enumerate(tif.pages):
                shape = page.shape

                if (
                    len(shape) != 2
                    or not 0 < shape[0] * shape[1]
                    <= MAX_PIXELS
                    or int(page.photometric) not in (0, 1)
                ):
                    raise ValueError(
                        "Ожидался монохромный TIFF."
                    )

                frames.append({
                    "kind": "tiff",
                    "index": i,
                    "width": shape[1],
                    "height": shape[0],
                    "photo": (
                        "MONOCHROME1"
                        if int(page.photometric) == 0
                        else "MONOCHROME2"
                    ),
                    "bits": int(page.bitspersample),
                    "spacing": None,
                    "detector": None,
                    "ratio": "",
                })

        return frames

    if suffix not in FORMATS:
        raise ValueError(
            "Неподдерживаемое расширение файла."
        )

    return [{
        "kind": "image",
        "photo": "MONOCHROME2",
        "spacing": None,
        "detector": None,
        "ratio": "",
    }]


def load_frame(path, frame):
    kind = frame["kind"]

    if kind == "dissoft":
        with open(path, "rb") as source:
            source.seek(frame["offset"])
            block = source.read(frame["length"])

        if len(block) != frame["length"]:
            raise ValueError(
                "Не прочитан весь массив."
            )

        raw = np.frombuffer(
            block,
            dtype="<u2",
        ).reshape(
            frame["height"],
            frame["width"],
        ).copy()

    elif kind == "dicom":
        from pydicom.pixels import pixel_array

        raw = pixel_array(
            str(path),
            index=frame["index"],
        )

    elif kind == "tiff":
        with tifffile.TiffFile(path) as tif:
            raw = tif.pages[
                frame["index"]
            ].asarray()

    else:
        data = np.fromfile(
            str(path),
            dtype=np.uint8,
        )

        raw = cv2.imdecode(
            data,
            cv2.IMREAD_UNCHANGED,
        )

        if raw is None:
            raise ValueError(
                "Изображение не читается."
            )

        if raw.ndim == 3:
            raw = cv2.cvtColor(
                raw,
                cv2.COLOR_BGR2GRAY,
            )

    if (
        raw.ndim != 2
        or raw.size == 0
        or raw.size > MAX_PIXELS
    ):
        raise ValueError(
            "Недопустимый размер изображения."
        )

    if raw.dtype.kind not in "uif":
        raise ValueError(
            "Неподдерживаемый тип пикселей."
        )

    if not np.isfinite(raw).all():
        raise ValueError(
            "Обнаружены NaN или Infinity."
        )

    if "height" in frame:
        expected = (
            frame["height"],
            frame["width"],
        )

        if raw.shape != expected:
            raise ValueError(
                "Геометрия массива не совпадает "
                "с метаданными."
            )

    raw = np.ascontiguousarray(raw)
    raw.setflags(write=False)

    return raw


# ==========================================================
# ОБРАБОТКА ИЗОБРАЖЕНИЯ
# ==========================================================

def robust_limits(array):
    sample = array[::3, ::3]

    low, high = np.percentile(
        sample,
        [0.2, 99.8],
    )

    if high <= low:
        low = float(array.min())
        high = float(array.max())

    if high <= low:
        high = low + 1

    return float(low), float(high)


def background_map(image, radius):
    h, w = image.shape

    small = cv2.resize(
        image,
        (max(1, w // 5), max(1, h // 5)),
        interpolation=cv2.INTER_AREA,
    )

    small = cv2.GaussianBlur(
        small,
        (0, 0),
        max(0.8, radius / 5.0),
    )

    return cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )


def normalize_raw(raw, photo, limits):
    low, high = limits

    span = max(1e-12, high - low)

    image = raw.astype(np.float32)
    image -= low
    image /= span

    if photo == "MONOCHROME1":
        image = 1.0 - image

    return image


def display8(image):
    return np.ascontiguousarray(
        np.clip(
            image * 255.0,
            0,
            255,
        ).astype(np.uint8)
    )


def original_image(raw, frame, limits):
    return display8(
        normalize_raw(
            raw,
            frame["photo"],
            limits,
        )
    )


def limit_detail(detail, strength):
    if strength <= 0:
        return detail

    limited = 0.06 * np.tanh(detail / 0.06)

    return (
        detail * (1.0 - strength)
        + limited * strength
    )


def process_image(raw, frame, settings, limits):
    image = normalize_raw(
        raw,
        frame["photo"],
        limits,
    )

    mode = settings["mode"]
    noise = settings["noise"] / 100.0

    if noise > 0:
        filtered = cv2.GaussianBlur(
            image,
            (0, 0),
            0.5 + noise * 1.8,
        )

        image = cv2.addWeighted(
            image,
            1.0 - noise,
            filtered,
            noise,
            0,
        )

    fine_gain = settings["fine"] / 100.0
    medium_gain = settings["medium"] / 100.0
    halo = settings["halo"] / 100.0
    bg_gain = settings["background"] / 100.0

    if mode in (1, 2, 3):
        strength = {
            1: 0.35,
            2: 0.65,
            3: 0.90,
        }[mode]

        bg = background_map(image, 45)

        image = (
            image
            - strength * bg
            + strength * 0.5
        )

    elif mode == 4:
        bg = background_map(image, 65)
        medium = background_map(image, 15)

        image = (
            0.42
            + (image - medium) * 2.3
            + (medium - bg) * 1.75
            + (bg - 0.5) * 0.20
        )

    elif mode == 5:
        fine = cv2.GaussianBlur(
            image, (0, 0), 1.5
        )

        middle = background_map(image, 12)
        broad = background_map(image, 55)

        image = (
            0.45
            + (image - fine) * 1.25
            + (fine - middle) * 2.0
            + (middle - broad) * 1.65
            + (broad - 0.5) * 0.20
        )

    elif mode == 6:
        bg = background_map(image, 50)

        sample = image[::5, ::5]
        spread = float(np.std(sample))

        strength = float(
            np.clip(
                0.35 + spread * 1.8,
                0.35,
                0.90,
            )
        )

        image = image - strength * (bg - 0.5)

    elif mode == 7:
        bg = background_map(image, 60)

        smooth = cv2.GaussianBlur(
            image, (0, 0), 2.0
        )

        detail = limit_detail(
            image - smooth,
            halo,
        )

        image = (
            0.5
            + (smooth - bg) * 1.5 * medium_gain
            + detail * 1.6 * fine_gain
            + (bg - 0.5) * (1.0 - bg_gain)
        )

    elif mode == 8:
        fine = cv2.GaussianBlur(
            image, (0, 0), 1.8
        )

        middle = background_map(image, 18)
        broad = background_map(image, 85)

        detail = limit_detail(
            image - fine,
            halo,
        )

        image = (
            0.50
            + detail * 1.30 * fine_gain
            + (fine - middle) * 2.30 * medium_gain
            + (middle - broad) * 1.60
            + (broad - 0.5) * (1.0 - bg_gain)
        )

    elif mode == 9:
        fine = cv2.GaussianBlur(
            image, (0, 0), 1.3
        )

        middle = cv2.GaussianBlur(
            image, (0, 0), 4.5
        )

        broad = background_map(image, 35)
        base = background_map(image, 90)

        detail = limit_detail(
            image - fine,
            halo,
        )

        image = (
            0.5
            + detail * 1.55 * fine_gain
            + (fine - middle) * 2.0 * medium_gain
            + (middle - broad) * 1.65
            + (broad - base) * 1.15
            + (base - 0.5) * (1.0 - bg_gain)
        )

    elif mode == 10:
        bg = background_map(image, 65)
        mid = background_map(image, 11)

        image = (
            0.5
            + limit_detail(image - mid, halo)
            * 1.3 * fine_gain
            + (mid - bg) * 1.8 * medium_gain
            + (bg - 0.5) * (1.0 - bg_gain)
        )

    elif mode == 11:
        bg = background_map(image, 28)

        image = (
            image
            - 0.55 * (bg - 0.5)
        )

    if mode != 0:
        p1, p2 = robust_limits(image)

        image = (
            (image - (p1 + p2) / 2.0)
            / max(0.035, p2 - p1)
            + 0.5
        )

    shift = (
        settings["shift"] - 1900
    ) / 1900.0

    width = 2.0 ** (
        (settings["width"] - 4500)
        / 2250.0
    )

    image = (
        (image - 0.5 - shift * 0.60)
        / width
        + 0.5
    )

    image = np.clip(image, 0, 1).astype(
        np.float32, copy=False
    )

    local = settings["local"] / 100.0

    if local > 0:
        if mode <= 5:
            # Совместимость с обработкой 1.3
            temp = np.round(
                image * 255
            ).astype(np.uint8)

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(12, 8),
            )

            enhanced = (
                clahe.apply(temp).astype(np.float32)
                / 255.0
            )

        else:
            # Локальный контраст в float32
            mean = cv2.blur(image, (41, 41))

            mean_square = cv2.blur(
                image * image, (41, 41)
            )

            deviation = np.sqrt(
                np.maximum(
                    mean_square - mean * mean,
                    0.0,
                )
            )

            gain = np.clip(
                0.08 / (deviation + 0.015),
                1.0,
                2.5,
            )

            enhanced = np.clip(
                mean + (image - mean) * gain,
                0,
                1,
            )

        image = cv2.addWeighted(
            image,
            1.0 - local,
            enhanced.astype(np.float32),
            local,
            0,
        )

    sharp = settings["sharp"] / 100.0

    if sharp > 0:
        blur = cv2.GaussianBlur(
            image, (0, 0), 1.35
        )

        if mode <= 5:
            image = cv2.addWeighted(
                image,
                1.0 + sharp,
                blur,
                -sharp,
                0,
            )
        else:
            detail = limit_detail(
                image - blur,
                halo,
            )

            image = image + detail * sharp

    gamma = 2.0 ** (
        (128 - settings["gamma"]) / 85.0
    )

    image = np.power(
        np.clip(image, 0, 1),
        gamma,
    )

    if settings["negative"]:
        image = 1.0 - image

    return display8(image)


def make_pixmap(array):
    data = np.ascontiguousarray(
        array, dtype=np.uint8
    )

    h, w = data.shape

    image = QImage(
        data.data,
        w,
        h,
        data.strides[0],
        QImage.Format_Grayscale8,
    ).copy()

    return QPixmap.fromImage(image)


def orient_array(array, settings):
    result = array

    if settings["flip_h"]:
        result = np.fliplr(result)

    if settings["flip_v"]:
        result = np.flipud(result)

    rotation = int(settings["rotation"]) % 360

    if rotation:
        result = np.rot90(
            result,
            -(rotation // 90),
        )

    return np.ascontiguousarray(result)


def write_json_atomic(path, value):
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    os.replace(temp, path)


# ==========================================================
# ОКНО ИЗОБРАЖЕНИЯ
# ==========================================================

class ImageView(QGraphicsView):
    position_changed = Signal(int, int)
    measured = Signal(float, float, float, float)
    roi_selected = Signal(object)
    zoom_changed = Signal(float)
    navigation_changed = Signal()

    def __init__(self):
        super().__init__()

        self.graphics_scene = QGraphicsScene(self)
        self.setScene(self.graphics_scene)

        self.pixmap_item = None
        self.marks = []
        self.tool = "pan"
        self.first_point = None
        self.preview = None

        self.setBackgroundBrush(
            QColor("#030508")
        )

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        self.setDragMode(
            QGraphicsView.ScrollHandDrag
        )

        self.setTransformationAnchor(
            QGraphicsView.AnchorUnderMouse
        )

        self.setResizeAnchor(
            QGraphicsView.AnchorViewCenter
        )

        self.setRenderHint(
            QPainter.SmoothPixmapTransform,
            False,
        )

    def clear_image(self):
        self.graphics_scene.clear()
        self.pixmap_item = None
        self.marks = []
        self.first_point = None
        self.preview = None
        self.resetTransform()

    def set_image(self, data):
        pixmap = make_pixmap(data)
        h, w = data.shape

        if self.pixmap_item is None:
            self.pixmap_item = (
                self.graphics_scene.addPixmap(pixmap)
            )
        else:
            self.pixmap_item.setPixmap(pixmap)

        self.graphics_scene.setSceneRect(
            0, 0, w, h
        )

    def current_zoom(self):
        transform = self.transform()

        return math.hypot(
            transform.m11(),
            transform.m12(),
        )

    def center_point(self):
        return self.mapToScene(
            self.viewport().rect().center()
        )

    def set_orientation(self, settings):
        if self.pixmap_item is None:
            return

        self.resetTransform()

        self.rotate(
            int(settings["rotation"])
        )

        self.scale(
            -1 if settings["flip_h"] else 1,
            -1 if settings["flip_v"] else 1,
        )

        self.fit_image()

    def fit_image(self):
        if self.pixmap_item is None:
            return

        self.fitInView(
            self.graphics_scene.sceneRect(),
            Qt.KeepAspectRatio,
        )

        self.zoom_changed.emit(
            self.current_zoom()
        )

        self.navigation_changed.emit()

    def set_zoom(self, target):
        if self.pixmap_item is None:
            return

        current = self.current_zoom()

        if current <= 0:
            return

        center = self.center_point()

        factor = target / current
        self.scale(factor, factor)
        self.centerOn(center)

        self.zoom_changed.emit(
            self.current_zoom()
        )

        self.navigation_changed.emit()

    def cancel_tool(self):
        self.first_point = None

        if self.preview is not None:
            self.graphics_scene.removeItem(
                self.preview
            )
            self.preview = None

    def set_tool(self, tool):
        self.cancel_tool()
        self.tool = tool

        self.setDragMode(
            QGraphicsView.ScrollHandDrag
            if tool == "pan"
            else QGraphicsView.NoDrag
        )

        self.viewport().setCursor(
            Qt.OpenHandCursor
            if tool == "pan"
            else Qt.CrossCursor
        )

    def wheelEvent(self, event):
        if self.pixmap_item is None:
            return

        factor = (
            1.2
            if event.angleDelta().y() > 0
            else 1 / 1.2
        )

        zoom = self.current_zoom() * factor

        if 0.005 <= zoom <= 64:
            self.scale(factor, factor)

            self.zoom_changed.emit(
                self.current_zoom()
            )

            self.navigation_changed.emit()

        event.accept()

    def mouseMoveEvent(self, event):
        point = self.mapToScene(
            event.position().toPoint()
        )

        self.position_changed.emit(
            math.floor(point.x()),
            math.floor(point.y()),
        )

        if (
            self.tool == "roi"
            and self.first_point is not None
            and self.preview is not None
        ):
            rect = QRectF(
                self.first_point,
                point,
            ).normalized()

            self.preview.setRect(
                rect.intersected(
                    self.graphics_scene.sceneRect()
                )
            )

        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if self.pixmap_item is None:
            return

        if event.button() == Qt.RightButton:
            self.cancel_tool()
            return

        if (
            self.tool != "pan"
            and event.button() == Qt.LeftButton
        ):
            point = self.mapToScene(
                event.position().toPoint()
            )

            if not self.graphics_scene.sceneRect().contains(
                point
            ):
                return

            if self.tool == "line":
                if self.first_point is None:
                    self.first_point = point
                else:
                    first = self.first_point
                    self.first_point = None

                    self.measured.emit(
                        first.x(),
                        first.y(),
                        point.x(),
                        point.y(),
                    )

            elif self.tool == "roi":
                self.cancel_tool()
                self.first_point = point

                pen = QPen(QColor("#facc15"))
                pen.setCosmetic(True)
                pen.setWidth(2)

                self.preview = (
                    self.graphics_scene.addRect(
                        QRectF(point, point),
                        pen,
                    )
                )

            return

        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if (
            self.tool == "roi"
            and self.first_point is not None
            and event.button() == Qt.LeftButton
        ):
            point = self.mapToScene(
                event.position().toPoint()
            )

            rect = QRectF(
                self.first_point,
                point,
            ).normalized()

            rect = rect.intersected(
                self.graphics_scene.sceneRect()
            )

            self.cancel_tool()

            if rect.width() >= 1 and rect.height() >= 1:
                self.roi_selected.emit([
                    math.floor(rect.left()),
                    math.floor(rect.top()),
                    math.ceil(rect.right()),
                    math.ceil(rect.bottom()),
                ])

            return

        super().mouseReleaseEvent(event)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.navigation_changed.emit()

    def clear_marks(self):
        for item in self.marks:
            self.graphics_scene.removeItem(item)

        self.marks = []
        self.cancel_tool()

    def add_line(self, coords):
        pen = QPen(QColor("#22e7d6"))
        pen.setWidth(2)
        pen.setCosmetic(True)

        self.marks.append(
            self.graphics_scene.addLine(
                *coords, pen
            )
        )

    def add_box(self, x, y, w, h, color="#ff435c"):
        pen = QPen(QColor(color))
        pen.setWidth(2)
        pen.setCosmetic(True)

        self.marks.append(
            self.graphics_scene.addRect(
                x, y, w, h, pen
            )
        )


# ==========================================================
# ОСНОВНОЕ ПРИЛОЖЕНИЕ
# ==========================================================

class DefectVision(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(APP_NAME)
        self.resize(1600, 930)

        self.path = None
        self.stamp = None

        self.raw = None
        self.original = None
        self.display = None
        self.limits = None

        self.frames = []
        self.frame_index = -1
        self.record = {}
        self.record_path = None
        self.diagnostic = []

        self.updating = False
        self.showing_original = False
        self.syncing = False
        self.busy = False

        self.watch_folder = None
        self.watch_states = {}
        self.imported = {}
        self.failed = {}

        self.thumb_queue = []
        self.last_mouse = None
        self.current_file_row = -1

        self.data_dir = Path(
            QStandardPaths.writableLocation(
                QStandardPaths.AppLocalDataLocation
            )
        ) / "records"

        self.data_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.profile_path = (
            self.data_dir.parent
            / "user_profile_1_4.json"
        )

        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(
            self.render_image
        )

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(
            self.save_record
        )

        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(3000)
        self.watch_timer.timeout.connect(
            self.check_folder
        )

        self.thumb_timer = QTimer(self)
        self.thumb_timer.setInterval(100)
        self.thumb_timer.timeout.connect(
            self.build_next_thumbnail
        )

        self.build_ui()
        self.setup_shortcuts()

        QApplication.instance().installEventFilter(
            self
        )

    def button(self, text, action):
        button = QPushButton(text)
        button.clicked.connect(
            lambda checked=False: action()
        )
        return button

    def check(self, text, action=None):
        widget = QCheckBox(text)

        if action is not None:
            widget.toggled.connect(action)

        return widget

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main = QVBoxLayout(central)
        main.setContentsMargins(6, 6, 6, 6)

        title = QLabel(
            APP_NAME
            + "     |     DIGITAL RADIOGRAPHY"
        )

        title.setObjectName("title")
        main.addWidget(title)

        toolbar = QHBoxLayout()

        for text, action in [
            ("Открыть", self.open_files),
            ("Папка", self.open_folder),
            ("Автоимпорт", self.start_watch),
            ("Стоп", self.stop_watch),
            ("Вписать", lambda: self.view.fit_image()),
            ("1:1", lambda: self.view.set_zoom(1)),
            ("Лента", self.toggle_strip),
            ("Сравнение", self.toggle_compare),
            ("Анализ", self.analyze),
            ("PDF", self.export_pdf),
            ("Диагностика", self.export_diagnostic),
        ]:
            toolbar.addWidget(
                self.button(text, action)
            )

        main.addLayout(toolbar)

        self.splitter = QSplitter(Qt.Horizontal)
        main.addWidget(self.splitter, 1)

        # Левая панель

        self.left = QWidget()
        left = QVBoxLayout(self.left)

        left.addWidget(
            QLabel("АРХИВ СТЫКОВ")
        )

        self.files = QListWidget()
        self.files.currentRowChanged.connect(
            self.select_file
        )

        left.addWidget(self.files, 2)

        self.frame_label = QLabel("ЭКСПОЗИЦИИ: 0")
        left.addWidget(self.frame_label)

        self.exposures = QListWidget()
        self.exposures.currentRowChanged.connect(
            self.select_frame
        )

        left.addWidget(self.exposures, 3)

        nav = QHBoxLayout()

        nav.addWidget(
            self.button(
                "◀ Назад",
                lambda: self.step_frame(-1),
            )
        )

        nav.addWidget(
            self.button(
                "Вперёд ▶",
                lambda: self.step_frame(1),
            )
        )

        left.addLayout(nav)

        left.addWidget(
            self.button(
                "Следующая непросмотренная",
                self.next_unreviewed,
            )
        )

        self.reviewed = self.check(
            "Просмотрено оператором",
            self.review_changed,
        )

        self.recheck = self.check(
            "Повторная проверка",
            self.review_changed,
        )

        self.keep_view = self.check(
            "Сохранять масштаб и позицию"
        )

        self.keep_view.setChecked(True)

        left.addWidget(self.reviewed)
        left.addWidget(self.recheck)
        left.addWidget(self.keep_view)

        self.progress_label = QLabel(
            "Просмотрено: 0 / 0"
        )

        left.addWidget(self.progress_label)

        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(220)

        left.addWidget(self.info)

        self.splitter.addWidget(self.left)

        # Рабочая область

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)

        self.image_title = QLabel(
            "Откройте цифровой радиографический снимок"
        )

        self.image_title.setObjectName("imageTitle")
        center_layout.addWidget(self.image_title)

        self.image_splitter = QSplitter(
            Qt.Horizontal
        )

        self.view = ImageView()

        self.view.position_changed.connect(
            self.update_gv
        )

        self.view.measured.connect(
            self.add_measurement
        )

        self.view.roi_selected.connect(
            self.set_roi
        )

        self.view.zoom_changed.connect(
            self.update_zoom
        )

        self.compare_view = ImageView()
        self.compare_view.setInteractive(False)

        self.compare_view.viewport().setAttribute(
            Qt.WA_TransparentForMouseEvents,
            True,
        )

        self.compare_view.setDragMode(
            QGraphicsView.NoDrag
        )

        self.compare_view.hide()

        self.image_splitter.addWidget(self.view)
        self.image_splitter.addWidget(
            self.compare_view
        )

        self.view.navigation_changed.connect(
            self.sync_compare
        )

        center_layout.addWidget(
            self.image_splitter, 1
        )

        self.lens = QLabel(self.view.viewport())
        self.lens.setFixedSize(256, 256)

        self.lens.setAttribute(
            Qt.WA_TransparentForMouseEvents,
            True,
        )

        self.lens.setStyleSheet(
            "background:#030508;"
            "border:2px solid #38bdf8;"
        )

        self.lens.hide()

        self.strip = QListWidget()

        self.strip.setViewMode(
            QListView.IconMode
        )

        self.strip.setFlow(
            QListView.LeftToRight
        )

        self.strip.setWrapping(False)

        self.strip.setMovement(
            QListView.Static
        )

        self.strip.setIconSize(QSize(165, 76))
        self.strip.setGridSize(QSize(182, 108))

        self.strip.setMaximumHeight(137)

        self.strip.setHorizontalScrollMode(
            QListView.ScrollPerPixel
        )

        self.strip.currentRowChanged.connect(
            self.strip_selected
        )

        self.strip.hide()

        center_layout.addWidget(self.strip)

        orientation = QHBoxLayout()

        orientation.addWidget(
            self.button(
                "↶ 90°",
                lambda: self.rotate_image(-90),
            )
        )

        orientation.addWidget(
            self.button(
                "↷ 90°",
                lambda: self.rotate_image(90),
            )
        )

        self.flip_v = self.check(
            "Отразить ↕",
            self.orientation_changed,
        )

        self.flip_h = self.check(
            "Отразить ↔",
            self.orientation_changed,
        )

        orientation.addWidget(self.flip_v)
        orientation.addWidget(self.flip_h)

        orientation.addWidget(
            self.button(
                "Сброс",
                self.reset_orientation,
            )
        )

        center_layout.addLayout(orientation)

        tools = QHBoxLayout()

        for text, tool in [
            ("Рука", "pan"),
            ("Линейка", "line"),
            ("ROI", "roi"),
        ]:
            tools.addWidget(
                self.button(
                    text,
                    lambda t=tool: self.set_tool(t),
                )
            )

        self.lens_enabled = self.check(
            "Лупа",
            self.lens_changed,
        )

        tools.addWidget(self.lens_enabled)

        self.lens_zoom = QComboBox()
        self.lens_zoom.addItems(
            ["×2", "×4", "×8", "×16"]
        )
        self.lens_zoom.setCurrentIndex(1)

        tools.addWidget(self.lens_zoom)

        self.lens_original = self.check(
            "Исходная"
        )

        tools.addWidget(self.lens_original)

        center_layout.addLayout(tools)

        coordinates = QHBoxLayout()

        self.gv_label = QLabel(
            "X: —   Y: —   GV: —"
        )

        self.zoom_label = QLabel(
            "Масштаб: —"
        )

        coordinates.addWidget(self.gv_label)
        coordinates.addStretch(1)
        coordinates.addWidget(self.zoom_label)

        center_layout.addLayout(coordinates)

        self.splitter.addWidget(center)

        # Правая панель

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(280)

        process_page = QWidget()
        process = QVBoxLayout(process_page)

        process.addWidget(
            QLabel("ПРОФИЛИ ОБРАБОТКИ")
        )

        profile_grid = QGridLayout()

        for i, name in enumerate(PROFILES):
            profile_grid.addWidget(
                self.button(
                    name,
                    lambda n=name: self.set_profile(n),
                ),
                i // 2,
                i % 2,
            )

        process.addLayout(profile_grid)

        self.mode = QComboBox()
        self.mode.addItems(MODES)

        self.mode.currentIndexChanged.connect(
            self.processing_changed
        )

        process.addWidget(self.mode)

        self.controls = {}

        for key, name, maximum in [
            ("gamma", "Гамма-коррекция", 255),
            ("shift", "Сдвиг диапазона", 3800),
            ("width", "Диапазон", 9000),
            ("sharp", "Резкость", 300),
            ("noise", "Шумоподавление", 100),
            ("local", "Локальный контраст", 100),
            ("fine", "Мелкие детали*", 250),
            ("medium", "Средние детали*", 250),
            ("halo", "Ограничение ореолов*", 100),
            ("background", "Выравнивание фона*", 100),
        ]:
            process.addWidget(
                self.make_slider(
                    key, name, maximum
                )
            )

        note = QLabel(
            "* Дополнительные регулировки "
            "используются новыми алгоритмами "
            "в зависимости от режима."
        )

        note.setWordWrap(True)
        process.addWidget(note)

        self.negative = self.check(
            "Негатив",
            self.processing_changed,
        )

        process.addWidget(self.negative)

        for text, action in [
            ("Автоокно по ROI", self.auto_roi),
            ("Сохранить свой профиль", self.save_profile),
            ("Загрузить свой профиль", self.load_profile),
            ("Применить ко всем кадрам", self.apply_all),
        ]:
            process.addWidget(
                self.button(text, action)
            )

        process.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(process_page)

        self.tabs.addTab(scroll, "Обработка")

        # Измерения

        measure_page = QWidget()
        measure = QVBoxLayout(measure_page)

        measure.addWidget(
            QLabel("ОБЛАСТЬ ROI")
        )

        measure.addWidget(
            self.button(
                "Выделить область мышью",
                lambda: self.set_tool("roi"),
            )
        )

        self.roi_info = QPlainTextEdit()
        self.roi_info.setReadOnly(True)
        self.roi_info.setMaximumHeight(180)

        measure.addWidget(self.roi_info)

        measure.addWidget(
            self.button(
                "Автоокно по ROI",
                self.auto_roi,
            )
        )

        measure.addWidget(
            self.button(
                "Очистить ROI и его окно",
                self.clear_roi,
            )
        )

        measure.addWidget(
            self.button(
                "Линейка — два щелчка",
                lambda: self.set_tool("line"),
            )
        )

        measure.addWidget(
            QLabel("Ручной масштаб объекта, мм/px")
        )

        self.scale = QDoubleSpinBox()
        self.scale.setRange(0, 100)
        self.scale.setDecimals(6)
        self.scale.setSingleStep(0.001)
        self.scale.setSpecialValueText("Не задан")

        self.scale.valueChanged.connect(
            self.scale_changed
        )

        measure.addWidget(self.scale)

        self.detector_label = QLabel(
            "Шаг детектора: —"
        )

        self.detector_label.setWordWrap(True)
        measure.addWidget(self.detector_label)

        self.measurements = QPlainTextEdit()
        self.measurements.setReadOnly(True)
        self.measurements.setMinimumHeight(95)

        measure.addWidget(self.measurements)

        measure.addWidget(
            self.button(
                "Удалить последнее измерение",
                self.undo_measurement,
            )
        )

        measure.addWidget(
            self.button(
                "Очистить измерения",
                self.clear_measurements,
            )
        )

        measure.addWidget(
            QLabel("Порог поиска областей, %")
        )

        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 100)
        self.threshold.setValue(6)
        self.threshold.setSingleStep(0.5)

        measure.addWidget(self.threshold)

        measure.addWidget(
            self.button(
                "Найти контрастные области",
                self.analyze,
            )
        )

        measure.addWidget(
            self.button(
                "Убрать рамки анализа",
                self.redraw_marks,
            )
        )

        measure_scroll = QScrollArea()
        measure_scroll.setWidgetResizable(True)
        measure_scroll.setWidget(measure_page)

        self.tabs.addTab(
            measure_scroll,
            "Измерения",
        )

        # Карточка

        card_page = QWidget()
        card_layout = QVBoxLayout(card_page)

        card_layout.addWidget(
            QLabel("ОБЩАЯ КАРТОЧКА СТЫКА")
        )

        form = QFormLayout()
        self.card_fields = {}

        for key, name in CARD_FIELDS:
            edit = QLineEdit()
            edit.textChanged.connect(
                self.schedule_save
            )

            self.card_fields[key] = edit
            form.addRow(name, edit)

        card_layout.addLayout(form)

        card_layout.addWidget(
            QLabel("Описание текущей экспозиции")
        )

        self.notes = QPlainTextEdit()
        self.notes.setMinimumHeight(130)

        self.notes.textChanged.connect(
            self.schedule_save
        )

        card_layout.addWidget(self.notes, 1)

        card_layout.addWidget(
            self.button(
                "Сохранить карточку",
                self.manual_save,
            )
        )

        card_layout.addWidget(
            self.button(
                "Проект заключения PDF",
                self.export_pdf,
            )
        )

        card_scroll = QScrollArea()
        card_scroll.setWidgetResizable(True)
        card_scroll.setWidget(card_page)

        self.tabs.addTab(card_scroll, "Стык")

        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([270, 1050, 330])

        warning = QLabel(
            "ЭКСПЕРИМЕНТАЛЬНАЯ ВЕРСИЯ 1.4. "
            "Сверяйте снимки со штатным ПО. "
            "Нормативная оценка не выполняется. "
            "Масштаб объекта требует проверки."
        )

        warning.setObjectName("warning")
        warning.setWordWrap(True)

        main.addWidget(warning)

        self.statusBar().showMessage(
            "Готово к работе"
        )

    def make_slider(self, key, name, maximum):
        group = QGroupBox(name)
        layout = QHBoxLayout(group)

        slider = QSlider(Qt.Horizontal)
        spin = QSpinBox()

        slider.setRange(0, maximum)
        spin.setRange(0, maximum)

        slider.setValue(DEFAULT_SETTINGS[key])
        spin.setValue(DEFAULT_SETTINGS[key])

        spin.setMinimumWidth(68)

        slider.valueChanged.connect(
            spin.setValue
        )

        spin.valueChanged.connect(
            slider.setValue
        )

        slider.valueChanged.connect(
            self.processing_changed
        )

        layout.addWidget(slider, 1)
        layout.addWidget(spin)

        self.controls[key] = slider

        return group

    # ------------------------------------------------------
    # Горячие клавиши
    # ------------------------------------------------------

    def setup_shortcuts(self):
        self.shortcuts = []

        actions = [
            ("Ctrl+O", self.open_files),
            ("Ctrl+S", self.manual_save),
            ("Ctrl+D", self.export_diagnostic),
            ("Ctrl+P", self.export_pdf),
            ("F2", lambda: self.set_profile("Оригинал")),
            ("F3", self.analyze),
            ("F4", self.view.fit_image),
            ("F5", lambda: self.set_profile("Энергия")),
            ("F6", lambda: self.set_profile("MAX")),
            ("F7", lambda: self.set_profile("PRO")),
            ("F8", lambda: self.set_profile("MAX II")),
            ("F9", lambda: self.set_profile("Малый диаметр")),
            ("F10", lambda: self.set_profile("Большой диаметр")),
            ("F11", self.toggle_fullscreen),
        ]

        for key, action in actions:
            shortcut = QShortcut(
                QKeySequence(key),
                self,
            )

            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)

    def eventFilter(self, obj, event):
        if event.type() in (
            QEvent.ApplicationDeactivate,
            QEvent.WindowDeactivate,
        ):
            if self.showing_original:
                self.temporary_original(False)

        if event.type() not in (
            QEvent.KeyPress,
            QEvent.KeyRelease,
        ):
            return super().eventFilter(obj, event)

        if (
            self.busy
            or QApplication.activeWindow() is not self
        ):
            return super().eventFilter(obj, event)

        key = event.key()

        if (
            key == Qt.Key_Space
            and event.type() == QEvent.KeyRelease
            and self.showing_original
        ):
            if not event.isAutoRepeat():
                self.temporary_original(False)

            return True

        focus = QApplication.focusWidget()

        if isinstance(
            focus,
            (
                QLineEdit,
                QPlainTextEdit,
                QAbstractSpinBox,
                QComboBox,
                QSlider,
            ),
        ):
            return super().eventFilter(obj, event)

        if event.modifiers() != Qt.NoModifier:
            return super().eventFilter(obj, event)

        if event.type() != QEvent.KeyPress:
            return super().eventFilter(obj, event)

        if key == Qt.Key_Space:
            if not event.isAutoRepeat():
                self.temporary_original(True)

            return True

        commands = {
            Qt.Key_1: lambda: self.view.set_zoom(1),
            Qt.Key_2: lambda: self.view.set_zoom(2),
            Qt.Key_3: lambda: self.view.set_zoom(3),
            Qt.Key_L: self.lens_enabled.toggle,
            Qt.Key_R: lambda: self.set_tool("line"),
            Qt.Key_A: lambda: self.set_tool("roi"),
            Qt.Key_N: self.negative.toggle,
            Qt.Key_Tab: self.toggle_panels,
            Qt.Key_Left: lambda: self.step_frame(-1),
            Qt.Key_Right: lambda: self.step_frame(1),
            Qt.Key_PageDown: lambda: self.step_frame(1),
            Qt.Key_PageUp: lambda: self.step_frame(-1),
            Qt.Key_Escape: lambda: self.set_tool("pan"),
        }

        action = commands.get(key)

        if action is not None:
            action()
            return True

        return super().eventFilter(obj, event)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def toggle_panels(self):
        visible = not self.left.isVisible()

        self.left.setVisible(visible)
        self.tabs.setVisible(visible)

    # ------------------------------------------------------
    # Файлы
    # ------------------------------------------------------

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть снимки",
            "",
            "Снимки (*.dcm *.DCM *.dicom "
            "*.diconde *.tif *.tiff "
            "*.png *.bmp *.jpg *.jpeg);;"
            "Все файлы (*.*)",
        )

        if not paths:
            return

        rows = [
            self.add_file(path)
            for path in paths
        ]

        if self.files.currentRow() == rows[0]:
            self.select_file(rows[0])
        else:
            self.files.setCurrentRow(rows[0])

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку снимков",
        )

        if not folder:
            return

        try:
            paths = sorted(
                path
                for path in Path(folder).iterdir()
                if path.is_file()
                and path.suffix.lower() in FORMATS
            )

            for path in paths:
                self.add_file(path)

            if (
                self.files.currentRow() < 0
                and self.files.count()
            ):
                self.files.setCurrentRow(0)

            self.statusBar().showMessage(
                f"Найдено файлов: {len(paths)}"
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Ошибка папки",
                str(error),
            )

    def add_file(self, path):
        path = str(Path(path).resolve())

        for i in range(self.files.count()):
            item = self.files.item(i)

            if os.path.normcase(
                item.data(Qt.UserRole)
            ) == os.path.normcase(path):
                return i

        item = QListWidgetItem(Path(path).name)
        item.setData(Qt.UserRole, path)
        item.setToolTip(path)

        self.files.addItem(item)

        return self.files.count() - 1

    def verify_source(self):
        if (
            self.path is None
            or self.stamp is None
            or file_stamp(self.path) != self.stamp
        ):
            raise ValueError(
                "Исходный файл изменился или недоступен. "
                "Откройте его заново."
            )

    def read_checked_frame(self, index):
        self.verify_source()

        raw = load_frame(
            self.path,
            self.frames[index],
        )

        self.verify_source()

        return raw

    # ------------------------------------------------------
    # Карточки — совместимость с 1.3
    # ------------------------------------------------------

    def get_record_path(self, path, stamp):
        key = (
            os.path.normcase(str(Path(path).resolve()))
            + "|"
            + str(stamp[0])
            + "|"
            + str(stamp[1])
        )

        digest = hashlib.sha256(
            key.encode("utf-8")
        ).hexdigest()

        return self.data_dir / (digest + ".json")

    def new_frame_record(self):
        return {
            "settings": dict(DEFAULT_SETTINGS),
            "notes": "",
            "lines": [],
            "scale": 0.0,
            "reviewed": False,
            "recheck": False,
            "roi": None,
            "window": None,
        }

    def load_record(self):
        path = self.get_record_path(
            self.path, self.stamp
        )

        record = {
            "card": {},
            "frames": [
                self.new_frame_record()
                for _ in self.frames
            ],
        }

        if path.exists():
            loaded = json.loads(
                path.read_text(encoding="utf-8")
            )

            if not (
                isinstance(loaded, dict)
                and isinstance(
                    loaded.get("card"), dict
                )
                and isinstance(
                    loaded.get("frames"), list
                )
                and len(loaded["frames"])
                == len(self.frames)
            ):
                raise ValueError(
                    "Структура карточки не совпадает. "
                    "Она не будет перезаписана."
                )

            record = loaded

            for entry in record["frames"]:
                if not isinstance(entry, dict):
                    raise ValueError(
                        "Повреждена карточка экспозиции."
                    )

                for key, value in (
                    self.new_frame_record().items()
                ):
                    entry.setdefault(key, value)

                settings = dict(DEFAULT_SETTINGS)
                settings.update(entry["settings"])

                if not 0 <= int(
                    settings["mode"]
                ) < len(MODES):
                    raise ValueError(
                        "Неизвестный режим обработки."
                    )

                entry["settings"] = settings

            backup = path.with_suffix(".before_1_4.bak")

            if not backup.exists():
                shutil.copy2(path, backup)

        self.record = record
        self.record_path = path

        self.updating = True

        try:
            for key, edit in self.card_fields.items():
                edit.setText(
                    str(record["card"].get(key, ""))
                )
        finally:
            self.updating = False

    def current_record(self):
        if (
            not self.record
            or self.frame_index < 0
            or self.frame_index >= len(
                self.record["frames"]
            )
        ):
            return None

        return self.record["frames"][
            self.frame_index
        ]

    def capture_current(self):
        if self.updating or not self.record:
            return

        self.record["card"].update({
            key: edit.text()
            for key, edit in self.card_fields.items()
        })

        entry = self.current_record()

        if entry is None:
            return

        entry["notes"] = self.notes.toPlainText()
        entry["scale"] = self.scale.value()
        entry["reviewed"] = self.reviewed.isChecked()
        entry["recheck"] = self.recheck.isChecked()

        settings = entry["settings"]

        for key, slider in self.controls.items():
            settings[key] = slider.value()

        settings["mode"] = self.mode.currentIndex()

        settings["negative"] = (
            self.negative.isChecked()
        )

        settings["flip_v"] = (
            self.flip_v.isChecked()
        )

        settings["flip_h"] = (
            self.flip_h.isChecked()
        )

    def schedule_save(self, *args):
        if not self.updating and self.record:
            self.save_timer.start(500)

    def save_record(self):
        self.save_timer.stop()

        if not self.record or not self.record_path:
            return True

        try:
            self.capture_current()

            write_json_atomic(
                self.record_path,
                self.record,
            )

            return True

        except Exception as error:
            self.statusBar().showMessage(
                "Ошибка сохранения: " + str(error)
            )

            return False

    def manual_save(self):
        if self.save_record():
            self.statusBar().showMessage(
                "Карточка сохранена."
            )
        else:
            QMessageBox.warning(
                self,
                "Карточка",
                "Ошибка сохранения карточки.",
            )

    # ------------------------------------------------------
    # Выбор файла и экспозиции
    # ------------------------------------------------------

    def clear_current(self):
        self.render_timer.stop()
        self.save_timer.stop()
        self.thumb_timer.stop()

        self.thumb_queue = []

        self.raw = None
        self.original = None
        self.display = None
        self.limits = None

        self.frame_index = -1
        self.frames = []
        self.record = {}
        self.record_path = None
        self.showing_original = False

        self.updating = True

        try:
            self.exposures.clear()
            self.strip.clear()
            self.info.clear()
            self.roi_info.clear()
            self.notes.clear()
            self.measurements.clear()

            self.reviewed.setChecked(False)
            self.recheck.setChecked(False)

            self.reviewed.setEnabled(False)
            self.recheck.setEnabled(False)

            self.scale.setValue(0)

            for edit in self.card_fields.values():
                edit.clear()

            self.view.clear_image()
            self.compare_view.clear_image()

            self.lens.hide()

            self.frame_label.setText(
                "ЭКСПОЗИЦИИ: 0"
            )

            self.progress_label.setText(
                "Просмотрено: 0 / 0"
            )

            self.image_title.setText(
                "Изображение не открыто"
            )

            self.gv_label.setText(
                "X: —   Y: —   GV: —"
            )

            self.zoom_label.setText(
                "Масштаб: —"
            )

            self.detector_label.setText(
                "Шаг детектора: —"
            )

        finally:
            self.updating = False

    def select_file(self, row):
        if row < 0 or self.busy:
            return

        if not self.save_record():
            self.files.blockSignals(True)

            self.files.setCurrentRow(
                self.current_file_row
            )

            self.files.blockSignals(False)

            QMessageBox.warning(
                self,
                "Карточка",
                "Не удалось сохранить предыдущую "
                "карточку. Переход отменён.",
            )

            return

        path = Path(
            self.files.item(row).data(Qt.UserRole)
        )

        self.clear_current()

        self.current_file_row = row
        self.path = path
        self.stamp = None

        self.diagnostic = [
            APP_NAME,
            "ДИАГНОСТИКА ЗАГРУЗКИ",
            datetime.now().isoformat(
                timespec="seconds"
            ),
            f"Имя файла: {path.name}",
            "",
        ]

        QApplication.setOverrideCursor(
            Qt.WaitCursor
        )

        try:
            self.stamp = file_stamp(path)

            self.frames = build_index(
                path, self.diagnostic
            )

            self.verify_source()
            self.load_record()

            self.updating = True

            for i in range(len(self.frames)):
                self.exposures.addItem(
                    f"Экспозиция №{i + 1:02d}"
                )

                self.strip.addItem(
                    f"№{i + 1:02d}"
                )

            self.updating = False

            self.frame_label.setText(
                f"ЭКСПОЗИЦИИ: {len(self.frames)}"
            )

            self.update_progress()
            self.exposures.setCurrentRow(0)

            if self.strip.isVisible():
                self.queue_thumbnails()

        except Exception as error:
            self.diagnostic.append(
                f"Ошибка: {type(error).__name__}: "
                f"{error}"
            )

            self.clear_current()

            self.info.setPlainText(
                "Ошибка открытия:\n" + str(error)
            )

            QMessageBox.warning(
                self,
                "Ошибка открытия",
                str(error)
                + "\n\nДиагностика: Ctrl+D.",
            )

        finally:
            self.updating = False
            QApplication.restoreOverrideCursor()

    def select_frame(self, index):
        if (
            self.updating
            or self.busy
            or not 0 <= index < len(self.frames)
        ):
            return

        self.capture_current()
        self.render_timer.stop()

        previous_shape = (
            self.raw.shape
            if self.raw is not None
            else None
        )

        previous_zoom = self.view.current_zoom()
        previous_center = self.view.center_point()

        self.showing_original = False
        self.raw = None
        self.original = None
        self.display = None
        self.frame_index = -1

        self.view.clear_image()
        self.compare_view.clear_image()
        self.lens.hide()

        self.reviewed.setEnabled(False)
        self.recheck.setEnabled(False)

        self.gv_label.setText(
            "X: —   Y: —   GV: —"
        )

        try:
            raw = self.read_checked_frame(index)

            self.raw = raw
            self.frame_index = index

            self.limits = robust_limits(raw)

            self.original = original_image(
                raw,
                self.frames[index],
                self.limits,
            )

            entry = self.current_record()

            self.updating = True

            self.restore_settings(
                entry["settings"]
            )

            self.notes.setPlainText(
                str(entry["notes"])
            )

            self.scale.setValue(
                float(entry["scale"])
            )

            self.reviewed.setChecked(
                bool(entry["reviewed"])
            )

            self.recheck.setChecked(
                bool(entry["recheck"])
            )

            self.strip.setCurrentRow(index)

            self.updating = False

            self.render_image(raise_errors=True)

            self.view.set_orientation(
                entry["settings"]
            )

            if (
                self.keep_view.isChecked()
                and previous_shape == raw.shape
                and previous_zoom > 0
            ):
                self.view.set_zoom(previous_zoom)
                self.view.centerOn(previous_center)

            if self.compare_view.isVisible():
                self.compare_view.set_image(
                    self.original
                )

                self.sync_compare()

            self.redraw_marks()
            self.update_roi_info()
            self.update_info()

            self.reviewed.setEnabled(True)
            self.recheck.setEnabled(True)

            self.statusBar().showMessage(
                f"Экспозиция {index + 1} "
                f"из {len(self.frames)}"
            )

            self.schedule_save()

        except Exception as error:
            self.raw = None
            self.original = None
            self.display = None
            self.frame_index = -1

            self.view.clear_image()
            self.compare_view.clear_image()

            self.updating = True

            self.notes.clear()
            self.measurements.clear()
            self.roi_info.clear()

            self.reviewed.setChecked(False)
            self.recheck.setChecked(False)

            self.updating = False

            self.info.setPlainText(
                "Ошибка экспозиции:\n" + str(error)
            )

            self.image_title.setText(
                "Ошибка открытия экспозиции"
            )

            self.diagnostic.append(
                f"Ошибка экспозиции {index + 1}: "
                f"{error}"
            )

            QMessageBox.warning(
                self,
                "Ошибка экспозиции",
                str(error),
            )

        finally:
            self.updating = False

    def step_frame(self, step):
        index = self.exposures.currentRow() + step

        if 0 <= index < len(self.frames):
            self.exposures.setCurrentRow(index)

    def next_unreviewed(self):
        if not self.record:
            return

        self.capture_current()

        total = len(self.frames)

        for step in range(1, total + 1):
            index = (
                self.frame_index + step
            ) % total

            entry = self.record["frames"][index]

            if (
                not entry["reviewed"]
                or entry["recheck"]
            ):
                self.exposures.setCurrentRow(index)
                return

        self.statusBar().showMessage(
            "Все экспозиции отмечены как просмотренные."
        )

    # ------------------------------------------------------
    # Профили и обработка
    # ------------------------------------------------------

    def restore_settings(self, settings):
        for key, slider in self.controls.items():
            slider.setValue(
                int(settings.get(
                    key, DEFAULT_SETTINGS[key]
                ))
            )

        self.mode.setCurrentIndex(
            int(settings["mode"])
        )

        self.negative.setChecked(
            bool(settings["negative"])
        )

        self.flip_v.setChecked(
            bool(settings["flip_v"])
        )

        self.flip_h.setChecked(
            bool(settings["flip_h"])
        )

    def processing_changed(self, *args):
        if self.updating or self.raw is None:
            return

        self.capture_current()
        self.render_timer.start(120)
        self.schedule_save()

    def render_image(self, raise_errors=False):
        if self.raw is None:
            return

        entry = self.current_record()

        if entry is None:
            return

        try:
            window = entry.get("window")
            limits = self.limits

            if window is not None:
                low, high = map(float, window)

                if not (
                    math.isfinite(low)
                    and math.isfinite(high)
                    and high > low
                ):
                    raise ValueError(
                        "Некорректное окно ROI."
                    )

                limits = (low, high)

            self.display = process_image(
                self.raw,
                self.frames[self.frame_index],
                entry["settings"],
                limits,
            )

            self.view.set_image(
                self.original
                if self.showing_original
                else self.display
            )

            self.update_image_title()

            if self.last_mouse is not None:
                self.update_lens(*self.last_mouse)

        except Exception as error:
            self.diagnostic.append(
                "Ошибка обработки: " + str(error)
            )

            self.display = None

            if self.original is not None:
                self.view.set_image(self.original)

            self.image_title.setText(
                "ОШИБКА ОБРАБОТКИ — исходное окно"
            )

            self.statusBar().showMessage(
                str(error)
            )

            if raise_errors:
                raise

    def update_image_title(self):
        entry = self.current_record()

        if entry is None:
            return

        mode = entry["settings"]["mode"]

        name = (
            "ОРИГИНАЛ / АВТООКНО"
            if self.showing_original
            else MODES[mode]
        )

        if (
            entry.get("window") is not None
            and not self.showing_original
        ):
            name += " · ROI"

        if self.compare_view.isVisible():
            name += " | справа: оригинал"

        self.image_title.setText(
            f"№{self.frame_index + 1:02d}"
            f" / {len(self.frames)}"
            f"    [{name}]"
        )

    def set_profile(self, name):
        entry = self.current_record()

        if entry is None:
            return

        (
            mode,
            gamma,
            shift,
            width,
            sharp,
            noise,
            local,
        ) = PROFILES[name]

        settings = entry["settings"]

        settings.update({
            "mode": mode,
            "gamma": gamma,
            "shift": shift,
            "width": width,
            "sharp": sharp,
            "noise": noise,
            "local": local,
            "fine": 100,
            "medium": 100,
            "halo": 50,
            "background": 90,
            "negative": False,
        })

        entry["window"] = None

        orientation_change = False

        if name == "Малый диаметр":
            orientation_change = not settings["flip_v"]
            settings["flip_v"] = True

        self.updating = True

        try:
            self.restore_settings(settings)
        finally:
            self.updating = False

        self.capture_current()
        self.render_timer.stop()
        self.render_image()

        if orientation_change:
            self.view.set_orientation(settings)

        self.schedule_save()

        self.statusBar().showMessage(
            "Профиль: " + name
        )

    def save_profile(self):
        entry = self.current_record()

        if entry is None:
            return

        self.capture_current()

        try:
            write_json_atomic(
                self.profile_path,
                entry["settings"],
            )

            self.statusBar().showMessage(
                "Пользовательский профиль сохранён."
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Профиль",
                str(error),
            )

    def load_profile(self):
        entry = self.current_record()

        if entry is None:
            return

        try:
            settings = dict(DEFAULT_SETTINGS)

            settings.update(
                json.loads(
                    self.profile_path.read_text(
                        encoding="utf-8"
                    )
                )
            )

            if not 0 <= int(
                settings["mode"]
            ) < len(MODES):
                raise ValueError(
                    "Неизвестный режим профиля."
                )

            self.updating = True

            entry["settings"] = settings
            entry["window"] = None

            self.restore_settings(settings)

            self.updating = False
            self.capture_current()

            self.render_image()
            self.view.set_orientation(settings)
            self.schedule_save()

        except Exception as error:
            QMessageBox.warning(
                self,
                "Профиль",
                str(error),
            )

        finally:
            self.updating = False

    def apply_all(self):
        entry = self.current_record()

        if entry is None:
            return

        self.capture_current()

        answer = QMessageBox.question(
            self,
            "Настройки",
            "Применить обработку и ориентацию "
            f"ко всем {len(self.frames)} экспозициям?\n\n"
            "Индивидуальные окна ROI будут сброшены.\n"
            "Области, линии и описания сохранятся.",
        )

        if answer != QMessageBox.Yes:
            return

        settings = dict(entry["settings"])

        for record in self.record["frames"]:
            record["settings"] = dict(settings)
            record["window"] = None

        self.render_image()

        if self.strip.isVisible():
            self.queue_thumbnails()

        self.manual_save()

    def temporary_original(self, enabled):
        if self.raw is None:
            return

        self.showing_original = enabled

        data = (
            self.original
            if enabled or self.display is None
            else self.display
        )

        if data is not None:
            self.view.set_image(data)

        self.update_image_title()

    # ------------------------------------------------------
    # Ориентация и сравнение
    # ------------------------------------------------------

    def orientation_changed(self, *args):
        if self.updating or self.raw is None:
            return

        self.capture_current()

        self.view.set_orientation(
            self.current_record()["settings"]
        )

        self.sync_compare()
        self.refresh_current_thumbnail()
        self.schedule_save()

    def rotate_image(self, angle):
        entry = self.current_record()

        if entry is None:
            return

        settings = entry["settings"]

        settings["rotation"] = (
            settings["rotation"] + angle
        ) % 360

        self.view.set_orientation(settings)
        self.sync_compare()
        self.refresh_current_thumbnail()
        self.schedule_save()

    def reset_orientation(self):
        entry = self.current_record()

        if entry is None:
            return

        self.updating = True

        self.flip_v.setChecked(False)
        self.flip_h.setChecked(False)

        entry["settings"]["rotation"] = 0

        self.updating = False
        self.orientation_changed()

    def toggle_compare(self):
        if self.raw is None:
            return

        visible = not self.compare_view.isVisible()

        if visible:
            self.compare_view.set_image(
                self.original
            )

        self.compare_view.setVisible(visible)

        if visible:
            self.image_splitter.setSizes(
                [500, 500]
            )

        self.update_image_title()

        QTimer.singleShot(
            0, self.sync_compare
        )

    def sync_compare(self):
        if (
            self.syncing
            or self.raw is None
            or not self.compare_view.isVisible()
            or self.compare_view.pixmap_item is None
        ):
            return

        self.syncing = True

        try:
            self.compare_view.setTransform(
                self.view.transform()
            )

            self.compare_view.centerOn(
                self.view.center_point()
            )

        finally:
            self.syncing = False

    def update_zoom(self, zoom):
        self.zoom_label.setText(
            f"Масштаб: {zoom * 100:.1f}%"
        )

    # ------------------------------------------------------
    # Лента миниатюр
    # ------------------------------------------------------

    def toggle_strip(self):
        visible = not self.strip.isVisible()
        self.strip.setVisible(visible)

        if visible:
            self.queue_thumbnails()
        else:
            self.thumb_timer.stop()

    def queue_thumbnails(self):
        self.thumb_queue = list(
            range(len(self.frames))
        )

        if self.thumb_queue:
            self.thumb_timer.start()

    def refresh_current_thumbnail(self):
        if (
            self.strip.isVisible()
            and self.frame_index >= 0
        ):
            if self.frame_index not in self.thumb_queue:
                self.thumb_queue.insert(
                    0, self.frame_index
                )

            self.thumb_timer.start()

    def build_next_thumbnail(self):
        if self.busy:
            return

        if not self.thumb_queue:
            self.thumb_timer.stop()
            return

        index = self.thumb_queue.pop(0)

        if not 0 <= index < len(self.frames):
            return

        try:
            raw = (
                self.raw
                if index == self.frame_index
                and self.raw is not None
                else self.read_checked_frame(index)
            )

            h, w = raw.shape

            factor = min(
                165 / w,
                76 / h,
                1.0,
            )

            small = cv2.resize(
                raw.astype(np.float32),
                (
                    max(1, round(w * factor)),
                    max(1, round(h * factor)),
                ),
                interpolation=cv2.INTER_AREA,
            )

            preview = original_image(
                small,
                self.frames[index],
                robust_limits(raw),
            )

            settings = self.record[
                "frames"
            ][index]["settings"]

            preview = orient_array(
                preview,
                settings,
            )

            pixmap = make_pixmap(preview).scaled(
                165,
                76,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )

            item = self.strip.item(index)

            if item is not None:
                item.setIcon(QIcon(pixmap))

                item.setToolTip(
                    "Обзорная миниатюра исходного окна. "
                    "Не предназначена для измерений."
                )

        except Exception as error:
            item = self.strip.item(index)

            if item is not None:
                item.setText(
                    f"№{index + 1:02d} — ошибка"
                )

                item.setToolTip(str(error))

            self.diagnostic.append(
                f"Ошибка миниатюры №{index + 1}: "
                f"{error}"
            )

    def strip_selected(self, index):
        if (
            not self.updating
            and 0 <= index < len(self.frames)
        ):
            self.exposures.setCurrentRow(index)

    # ------------------------------------------------------
    # Лупа и значения GV
    # ------------------------------------------------------

    def lens_changed(self, enabled):
        if not enabled:
            self.lens.hide()

    def update_gv(self, x, y):
        if self.raw is None:
            return

        h, w = self.raw.shape

        if 0 <= x < w and 0 <= y < h:
            value = self.raw[y, x]

            self.gv_label.setText(
                f"X: {x}    Y: {y}    "
                f"GV: {float(value):.3f}"
            )

            self.last_mouse = (x, y)
            self.update_lens(x, y)

        else:
            self.gv_label.setText(
                "X: —   Y: —   GV: —"
            )

            self.lens.hide()

    def update_lens(self, x, y):
        if (
            not self.lens_enabled.isChecked()
            or self.raw is None
        ):
            self.lens.hide()
            return

        source = (
            self.original
            if self.lens_original.isChecked()
            or self.showing_original
            else self.display
        )

        if source is None:
            self.lens.hide()
            return

        h, w = source.shape

        if not (
            0 <= x < w
            and 0 <= y < h
        ):
            self.lens.hide()
            return

        factor = [2, 4, 8, 16][
            self.lens_zoom.currentIndex()
        ]

        side = 256 // factor
        half = side // 2

        crop = np.zeros(
            (side, side),
            dtype=np.uint8,
        )

        x0 = max(0, x - half)
        y0 = max(0, y - half)
        x1 = min(w, x - half + side)
        y1 = min(h, y - half + side)

        dx = x0 - (x - half)
        dy = y0 - (y - half)

        crop[
            dy:dy + y1 - y0,
            dx:dx + x1 - x0,
        ] = source[y0:y1, x0:x1]

        crop = orient_array(
            crop,
            self.current_record()["settings"],
        )

        enlarged = cv2.resize(
            crop,
            (256, 256),
            interpolation=cv2.INTER_NEAREST,
        )

        pixmap = make_pixmap(enlarged)

        painter = QPainter(pixmap)

        painter.setPen(
            QPen(QColor("#38bdf8"), 1)
        )

        painter.drawLine(110, 128, 122, 128)
        painter.drawLine(134, 128, 146, 128)
        painter.drawLine(128, 110, 128, 122)
        painter.drawLine(128, 134, 128, 146)

        painter.end()

        self.lens.setPixmap(pixmap)

        viewport = self.view.viewport()

        cursor = self.view.mapFromScene(
            QPointF(x, y)
        )

        left = (
            10
            if cursor.x() > viewport.width() / 2
            else max(0, viewport.width() - 266)
        )

        self.lens.move(left, 10)
        self.lens.show()
        self.lens.raise_()

    # ------------------------------------------------------
    # ROI
    # ------------------------------------------------------

    def set_tool(self, tool):
        self.view.set_tool(tool)

        if tool == "roi":
            self.tabs.setCurrentIndex(1)

            message = (
                "ROI: зажмите левую кнопку мыши "
                "и выделите прямоугольник."
            )

        elif tool == "line":
            self.tabs.setCurrentIndex(1)

            message = (
                "Линейка: укажите две точки. "
                "Правая кнопка — отмена."
            )

        else:
            message = "Перемещение изображения."

        self.view.setFocus()

        self.statusBar().showMessage(message)

    def set_roi(self, coords):
        entry = self.current_record()

        if entry is None:
            return

        h, w = self.raw.shape

        x0, y0, x1, y1 = map(int, coords)

        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))

        if x1 <= x0 or y1 <= y0:
            return

        entry["roi"] = [x0, y0, x1, y1]

        if entry.get("window") is not None:
            entry["window"] = None
            self.render_image()

        self.update_roi_info()
        self.redraw_marks()
        self.schedule_save()

    def roi_array(self):
        entry = self.current_record()

        if (
            entry is None
            or self.raw is None
            or not entry.get("roi")
        ):
            return None

        x0, y0, x1, y1 = map(
            int, entry["roi"]
        )

        h, w = self.raw.shape

        if not (
            0 <= x0 < x1 <= w
            and 0 <= y0 < y1 <= h
        ):
            return None

        return self.raw[y0:y1, x0:x1]

    def update_roi_info(self):
        region = self.roi_array()

        if region is None:
            self.roi_info.setPlainText(
                "Область не выделена."
            )
            return

        h, w = region.shape

        self.roi_info.setPlainText(
            f"Ширина: {w} px\n"
            f"Высота: {h} px\n"
            f"Пикселей: {region.size}\n"
            f"GV MIN: {float(region.min()):.3f}\n"
            f"GV MAX: {float(region.max()):.3f}\n"
            f"GV MEAN: "
            f"{region.mean(dtype=np.float64):.3f}\n"
            f"GV STD: "
            f"{region.std(dtype=np.float64):.3f}\n"
            "Статистика по исходным GV."
        )

    def auto_roi(self):
        region = self.roi_array()
        entry = self.current_record()

        if region is None or entry is None:
            self.set_tool("roi")

            QMessageBox.information(
                self,
                "ROI",
                "Сначала выделите мышью "
                "область сварного шва.",
            )

            return

        if region.size < 16:
            QMessageBox.information(
                self,
                "ROI",
                "Выберите область не менее 16 пикселей.",
            )
            return

        low, high = np.percentile(
            region, [0.5, 99.5]
        )

        if high <= low:
            QMessageBox.warning(
                self,
                "ROI",
                "В области недостаточно контраста.",
            )
            return

        self.set_profile("Оригинал")

        entry["window"] = [
            float(low),
            float(high),
        ]

        self.render_image()
        self.schedule_save()

        self.statusBar().showMessage(
            f"Окно по ROI: "
            f"{low:.2f} … {high:.2f} GV"
        )

    def clear_roi(self):
        entry = self.current_record()

        if entry is None:
            return

        entry["roi"] = None
        entry["window"] = None

        self.roi_info.clear()
        self.redraw_marks()
        self.render_image()
        self.schedule_save()

    # ------------------------------------------------------
    # Линейка
    # ------------------------------------------------------

    def add_measurement(self, x1, y1, x2, y2):
        entry = self.current_record()

        if entry is None:
            return

        if math.hypot(
            x2 - x1, y2 - y1
        ) < 0.001:
            return

        entry["lines"].append(
            [x1, y1, x2, y2]
        )

        self.redraw_marks()
        self.schedule_save()

    def measurement_text(self, line, scale):
        x1, y1, x2, y2 = line

        distance = math.hypot(
            x2 - x1, y2 - y1
        )

        result = f"{distance:.2f} px"

        if scale > 0:
            result += (
                f" = {distance * scale:.3f} мм "
                "(ручной масштаб)"
            )

        return result

    def redraw_marks(self):
        self.view.clear_marks()

        entry = self.current_record()

        if entry is None:
            return

        lines = []

        for i, line in enumerate(entry["lines"]):
            self.view.add_line(line)

            lines.append(
                f"{i + 1}. "
                + self.measurement_text(
                    line,
                    self.scale.value(),
                )
            )

        self.measurements.setPlainText(
            "\n".join(lines)
        )

        if self.roi_array() is not None:
            x0, y0, x1, y1 = entry["roi"]

            self.view.add_box(
                x0, y0,
                x1 - x0,
                y1 - y0,
                "#facc15",
            )

    def scale_changed(self, *args):
        if self.updating:
            return

        self.capture_current()
        self.redraw_marks()
        self.schedule_save()

    def undo_measurement(self):
        entry = self.current_record()

        if entry and entry["lines"]:
            entry["lines"].pop()

            self.redraw_marks()
            self.schedule_save()

    def clear_measurements(self):
        entry = self.current_record()

        if entry is None:
            return

        entry["lines"] = []
        self.redraw_marks()
        self.schedule_save()

    # ------------------------------------------------------
    # Контрастные области
    # ------------------------------------------------------

    def analyze(self):
        if self.raw is None:
            return

        self.redraw_marks()

        QApplication.setOverrideCursor(
            Qt.WaitCursor
        )

        try:
            image = self.raw.astype(np.float32)

            span = float(
                image.max() - image.min()
            )

            if span <= 0:
                raise ValueError(
                    "Нет контраста изображения."
                )

            background = cv2.blur(
                image, (51, 51)
            )

            difference = cv2.absdiff(
                image, background
            )

            threshold = (
                span * self.threshold.value() / 100
            )

            mask = (
                difference > threshold
            ).astype(np.uint8)

            count, labels, stats, centers = (
                cv2.connectedComponentsWithStats(
                    mask,
                    connectivity=8,
                )
            )

            found = []

            for i in range(1, count):
                x, y, w, h, area = [
                    int(v) for v in stats[i]
                ]

                if 15 <= area <= 15000:
                    found.append(
                        (area, x, y, w, h)
                    )

            found.sort(reverse=True)

            for area, x, y, w, h in found[:300]:
                self.view.add_box(x, y, w, h)

            self.statusBar().showMessage(
                f"Контрастных областей: {len(found)}. "
                f"Показано: {min(300, len(found))}. "
                "Это не классификация дефектов."
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Анализ",
                str(error),
            )

        finally:
            QApplication.restoreOverrideCursor()

    # ------------------------------------------------------
    # Статусы и информация
    # ------------------------------------------------------

    def review_changed(self, *args):
        if self.updating or self.raw is None:
            return

        self.capture_current()
        self.update_progress()
        self.schedule_save()

    def update_progress(self):
        if not self.record:
            return

        total = len(self.record["frames"])

        reviewed = 0
        recheck = 0

        for i, entry in enumerate(
            self.record["frames"]
        ):
            done = bool(entry.get("reviewed"))
            repeat = bool(entry.get("recheck"))

            if repeat:
                recheck += 1
                symbol = "!"
                color = "#facc15"

            elif done:
                reviewed += 1
                symbol = "✓"
                color = "#69e6aa"

            else:
                symbol = "○"
                color = "#dce8f6"

            item = self.exposures.item(i)

            if item:
                item.setText(
                    f"{symbol} Экспозиция №{i + 1:02d}"
                )

                item.setForeground(QColor(color))

            thumb = self.strip.item(i)

            if thumb:
                thumb.setText(
                    f"{symbol} №{i + 1:02d}"
                )

                thumb.setForeground(QColor(color))

        percent = (
            round(reviewed * 100 / total)
            if total
            else 0
        )

        self.progress_label.setText(
            f"Просмотрено: {reviewed} / {total}"
            f" ({percent}%)\n"
            f"На повторную проверку: {recheck}"
        )

    def update_info(self):
        if self.raw is None:
            return

        frame = self.frames[self.frame_index]

        h, w = self.raw.shape

        def spacing_text(value):
            if not value:
                return "не определён"

            return (
                f"{value[0]:.6g} × "
                f"{value[1]:.6g} мм"
            )

        source = {
            "dissoft": "Дисофт64 / проверочный",
            "dicom": "Стандартный DICOM",
            "tiff": "TIFF",
            "image": "Вспомогательное изображение",
        }.get(frame["kind"], "")

        detector = frame.get("detector")

        text = (
            f"{source}\n"
            f"Размер: {w} × {h}\n"
            f"Тип: {self.raw.dtype}\n"
            f"{frame['photo']}\n"
            f"GV MIN: {self.raw.min():.3f}\n"
            f"GV MAX: {self.raw.max():.3f}\n"
            f"GV MEAN: "
            f"{self.raw.mean(dtype=np.float64):.3f}\n"
            f"Pixel Spacing:\n"
            f"{spacing_text(frame.get('spacing'))}\n"
            f"Детектор:\n"
            f"{spacing_text(detector)}"
        )

        if frame.get("ratio"):
            text += (
                "\nТег сжатия: "
                + str(frame["ratio"])
                + "\nИстория требует проверки."
            )

        self.info.setPlainText(text)

        self.detector_label.setText(
            "Шаг детектора: "
            + spacing_text(detector)
            + "\nМасштаб объекта "
            "не подтверждён."
        )

    # ------------------------------------------------------
    # Автоимпорт
    # ------------------------------------------------------

    def start_watch(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Папка экспорта Дисофт64",
        )

        if not folder:
            return

        self.watch_folder = Path(folder)

        self.watch_states.clear()
        self.imported.clear()
        self.failed.clear()

        self.watch_timer.start()
        self.check_folder()

        self.statusBar().showMessage(
            "Автоимпорт: " + folder
        )

    def stop_watch(self):
        self.watch_timer.stop()
        self.watch_folder = None

        self.statusBar().showMessage(
            "Автоимпорт остановлен."
        )

    def check_folder(self):
        if self.busy or not self.watch_folder:
            return

        try:
            paths = list(
                self.watch_folder.iterdir()
            )

        except Exception as error:
            self.statusBar().showMessage(
                "Папка недоступна: " + str(error)
            )
            return

        for path in paths:
            try:
                if (
                    not path.is_file()
                    or path.suffix.lower() not in FORMATS
                ):
                    continue

                stamp = file_stamp(path)

                if stamp[0] == 0:
                    continue

                if self.imported.get(path) == stamp:
                    continue

                if self.failed.get(path) == stamp:
                    continue

                previous = self.watch_states.get(path)
                self.watch_states[path] = stamp

                if previous != stamp:
                    continue

                try:
                    frames = build_index(path, [])

                    test = load_frame(
                        path, frames[0]
                    )

                    del test

                    if file_stamp(path) != stamp:
                        continue

                    self.imported[path] = stamp
                    row = self.add_file(path)

                    if self.files.currentRow() < 0:
                        self.files.setCurrentRow(row)

                    if (
                        self.path is not None
                        and path.resolve() == self.path.resolve()
                        and self.stamp != stamp
                    ):
                        self.statusBar().showMessage(
                            "Открытый файл изменён. "
                            "Откройте его заново."
                        )
                    else:
                        self.statusBar().showMessage(
                            f"Импорт: {path.name}, "
                            f"экспозиций: {len(frames)}"
                        )

                except Exception:
                    if file_stamp(path) == stamp:
                        self.failed[path] = stamp
                        self.add_file(path)

            except OSError:
                continue

    # ------------------------------------------------------
    # Диагностика всех экспозиций
    # ------------------------------------------------------

    def export_diagnostic(self):
        if self.busy:
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить диагностику",
            str(
                Path.home()
                / "DefectVision_Diagnostic_1_4.txt"
            ),
            "Текстовый файл (*.txt)",
        )

        if not target:
            return

        if not target.lower().endswith(".txt"):
            target += ".txt"

        lines = list(self.diagnostic)

        if not lines:
            lines = [
                APP_NAME,
                "Нет результатов открытия файла.",
            ]

        progress = None
        self.busy = True

        try:
            if self.path is not None:
                if Path(target).resolve() == self.path.resolve():
                    raise ValueError(
                        "Нельзя перезаписать снимок."
                    )

            if self.frames and self.path is not None:
                self.verify_source()

                progress = QProgressDialog(
                    "Проверка исходного файла...",
                    "Отмена",
                    0,
                    len(self.frames) + 1,
                    self,
                )

                progress.setWindowTitle(
                    "Диагностика DICONDE"
                )

                progress.setWindowModality(
                    Qt.ApplicationModal
                )

                progress.setMinimumDuration(0)
                progress.setValue(0)

                digest = hashlib.sha256()

                with open(self.path, "rb") as source:
                    while True:
                        block = source.read(
                            4 * 1024 * 1024
                        )

                        if not block:
                            break

                        digest.update(block)

                        QApplication.processEvents()

                        if progress.wasCanceled():
                            return

                self.verify_source()

                lines.extend([
                    "",
                    "КОНТРОЛЬ ЦЕЛОСТНОСТИ",
                    f"SHA-256 файла: {digest.hexdigest()}",
                    f"Размер: {self.stamp[0]} байт",
                    f"Экспозиций: {len(self.frames)}",
                    "",
                    "СТАТИСТИКА ВСЕХ ЭКСПОЗИЦИЙ",
                ])

                progress.setValue(1)

                successful = 0

                for index, frame in enumerate(
                    self.frames
                ):
                    progress.setLabelText(
                        f"Проверка экспозиции "
                        f"{index + 1} из {len(self.frames)}"
                    )

                    QApplication.processEvents()

                    if progress.wasCanceled():
                        return

                    try:
                        raw = self.read_checked_frame(
                            index
                        )

                        raw_hash = hashlib.sha256(
                            raw.tobytes(order="C")
                        ).hexdigest()

                        lines.extend([
                            "",
                            "=" * 46,
                            f"ЭКСПОЗИЦИЯ №{index + 1:02d}",
                            f"Размер: {raw.shape}",
                            f"Тип: {raw.dtype}",
                            f"Фотометрия: {frame['photo']}",
                            f"GV MIN: {raw.min()}",
                            f"GV MAX: {raw.max()}",
                            f"GV MEAN: "
                            f"{raw.mean(dtype=np.float64):.6f}",
                            f"GV STD: "
                            f"{raw.std(dtype=np.float64):.6f}",
                            f"SHA-256 массива: {raw_hash}",
                        ])

                        if frame["kind"] == "dissoft":
                            with open(
                                self.path, "rb"
                            ) as source:
                                source.seek(
                                    frame["offset"]
                                )

                                block = source.read(
                                    frame["length"]
                                )

                            block_hash = hashlib.sha256(
                                block
                            ).hexdigest()

                            if (
                                len(block) != frame["length"]
                                or block != raw.tobytes(
                                    order="C"
                                )
                            ):
                                raise ValueError(
                                    "Байты массива не совпадают "
                                    "с Pixel Data."
                                )

                            lines.extend([
                                f"SHA-256 Pixel Data: "
                                f"{block_hash}",
                                "Побайтовая проверка: "
                                "СОВПАДАЕТ",
                            ])

                        if (
                            index == self.frame_index
                            and self.raw is not None
                        ):
                            same = (
                                raw.dtype == self.raw.dtype
                                and np.array_equal(
                                    raw, self.raw
                                )
                            )

                            lines.append(
                                "Повторное чтение текущего "
                                "массива: "
                                + (
                                    "СОВПАДАЕТ"
                                    if same
                                    else "РАСХОЖДЕНИЕ"
                                )
                            )

                            if not same:
                                raise ValueError(
                                    "Расхождение повторного чтения."
                                )

                        successful += 1
                        del raw

                    except Exception as error:
                        lines.append(
                            f"ОШИБКА: {error}"
                        )

                    progress.setValue(index + 2)

                self.verify_source()

                lines.extend([
                    "",
                    "=" * 46,
                    "РЕЗУЛЬТАТ",
                    f"Успешно прочитано: "
                    f"{successful} / {len(self.frames)}",
                    "Исходный файл не редактировался.",
                    "GV рассчитаны до экранной обработки.",
                    "Modality LUT и VOI LUT не применялись.",
                    "Совпадение байтов не подтверждает "
                    "историю формирования снимка.",
                    "Калибровка объекта не подтверждена.",
                    "Необходима сверка со штатным ПО.",
                    "КОНЕЦ ОТЧЁТА",
                ])

            Path(target).write_text(
                "\n".join(lines),
                encoding="utf-8-sig",
            )

            self.statusBar().showMessage(
                "Диагностика сохранена: " + target
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Ошибка диагностики",
                str(error),
            )

        finally:
            if progress is not None:
                progress.close()

            self.busy = False

    # ------------------------------------------------------
    # PDF
    # ------------------------------------------------------

    def export_pdf(self):
        if not self.record or not self.frames:
            QMessageBox.information(
                self,
                "PDF",
                "Сначала откройте снимок.",
            )
            return

        if not self.save_record():
            QMessageBox.warning(
                self,
                "PDF",
                "Не удалось сохранить карточку.",
            )
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Проект заключения",
            str(
                Path.home()
                / "DefectVision_Conclusion.pdf"
            ),
            "Документ PDF (*.pdf)",
        )

        if not target:
            return

        if not target.lower().endswith(".pdf"):
            target += ".pdf"

        try:
            self.verify_source()

            if Path(target).resolve() == self.path.resolve():
                raise ValueError(
                    "Нельзя перезаписать снимок."
                )

            card = self.record["card"]

            def esc(value):
                return html.escape(
                    str(value)
                ).replace("\n", "<br>")

            details = "".join(
                f"<p><b>{esc(name)}:</b> "
                f"{esc(card.get(key, ''))}</p>"
                for key, name in CARD_FIELDS
            )

            rows = []
            reviewed = 0
            recheck = 0

            for i, entry in enumerate(
                self.record["frames"]
            ):
                measurements = [
                    self.measurement_text(
                        line,
                        entry.get("scale", 0),
                    )
                    for line in entry.get("lines", [])
                ]

                if entry.get("recheck"):
                    status = "ПОВТОРНАЯ ПРОВЕРКА"
                    recheck += 1

                elif entry.get("reviewed"):
                    status = "Просмотрено"
                    reviewed += 1

                else:
                    status = "НЕ ПРОСМОТРЕНО"

                rows.append(
                    "<tr>"
                    f"<td>{i + 1}</td>"
                    f"<td>{esc(status)}</td>"
                    f"<td>{esc(entry.get('notes', ''))}</td>"
                    f"<td>{esc(chr(10).join(measurements))}</td>"
                    "</tr>"
                )

            body = f"""
            <html>
            <head>
            <style>
            body {{
                font-family: Arial;
                font-size: 10pt;
            }}
            h1 {{
                text-align: center;
                font-size: 16pt;
            }}
            p {{
                margin: 4px;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
            }}
            td, th {{
                border: 1px solid #333;
                padding: 5px;
            }}
            </style>
            </head>
            <body>
            <h1>ПРОЕКТ ЗАКЛЮЧЕНИЯ РК</h1>
            <p><b>Не является утверждённым
            заключением.</b></p>
            <p>Дата формирования:
            {datetime.now().strftime("%d.%m.%Y")}</p>
            {details}
            <p>Файл: {esc(self.path.name)}</p>
            <p>Количество экспозиций:
            {len(self.frames)}</p>
            <p>Просмотрено: {reviewed}.
            Повторная проверка: {recheck}.</p>
            <br>
            <table>
            <tr>
            <th>№</th>
            <th>Статус</th>
            <th>Описание оператора</th>
            <th>Измерения</th>
            </tr>
            {''.join(rows)}
            </table>
            <br>
            <p>Решение специалиста:
            ______________________________</p>
            <p>Контроль произвёл:
            ______________________________</p>
            <p>Заключение выдал:
            ______________________________</p>
            <p>Проверено:
            ______________________________</p>
            <br>
            <p>Автоматическая нормативная оценка
            не выполнялась. Масштаб и измерения
            требуют проверки.</p>
            <p>{APP_NAME}. Экспериментальная версия.</p>
            </body></html>
            """

            writer = QPdfWriter(target)
            writer.setResolution(96)

            document = QTextDocument()
            document.setHtml(body)
            document.print_(writer)

            del writer

            if (
                not Path(target).exists()
                or Path(target).stat().st_size == 0
            ):
                raise ValueError(
                    "PDF не был создан."
                )

            self.statusBar().showMessage(
                "Проект PDF сохранён."
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Ошибка PDF",
                str(error),
            )

    def closeEvent(self, event):
        if self.busy:
            event.ignore()
            return

        if not self.save_record():
            answer = QMessageBox.question(
                self,
                "Карточка не сохранена",
                "Закрыть без сохранения?",
            )

            if answer != QMessageBox.Yes:
                event.ignore()
                return

        self.watch_timer.stop()
        self.thumb_timer.stop()
        self.render_timer.stop()

        QApplication.instance().removeEventFilter(
            self
        )

        event.accept()


# ==========================================================
# ОФОРМЛЕНИЕ
# ==========================================================

STYLE = """
QWidget {
    background: #101722;
    color: #e1eaf6;
    font-family: "Segoe UI";
    font-size: 13px;
}

QMainWindow {
    background: #0b1018;
}

QLabel#title {
    color: #38bdf8;
    font-size: 22px;
    font-weight: bold;
    padding: 4px;
}

QLabel#imageTitle {
    color: #8cdaff;
    font-size: 14px;
    font-weight: bold;
    padding: 5px;
    background: #172535;
}

QLabel#warning {
    color: #fbbf24;
    background: #332712;
    border: 1px solid #73551c;
    padding: 6px;
    border-radius: 4px;
}

QPushButton {
    background: #223650;
    border: 1px solid #385574;
    padding: 6px;
    border-radius: 5px;
}

QPushButton:hover {
    background: #315a82;
    border: 1px solid #4ba6d6;
}

QPushButton:pressed {
    background: #0369a1;
}

QPushButton:disabled {
    color: #64748b;
    background: #17202e;
}

QListWidget {
    background: #111d2c;
    border: 1px solid #344962;
    border-radius: 5px;
    padding: 3px;
}

QListWidget::item {
    padding: 5px;
}

QListWidget::item:selected {
    background: #07577f;
    color: white;
}

QListWidget::item:hover {
    background: #203e56;
}

QPlainTextEdit,
QLineEdit,
QSpinBox,
QDoubleSpinBox,
QComboBox {
    background: #0c1520;
    color: #dbeafe;
    border: 1px solid #344962;
    border-radius: 4px;
    padding: 5px;
}

QComboBox QAbstractItemView {
    background: #152639;
    selection-background-color: #07577f;
}

QGroupBox {
    border: 1px solid #31465f;
    border-radius: 5px;
    margin-top: 8px;
    padding-top: 10px;
    color: #b8d9ef;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}

QTabWidget::pane {
    border: 1px solid #344962;
}

QTabBar::tab {
    background: #1c2c40;
    padding: 8px;
    border: 1px solid #344962;
}

QTabBar::tab:selected {
    background: #07577f;
    color: white;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #344962;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #16a4da;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #38bdf8;
    width: 15px;
    height: 15px;
    margin: -5px 0;
    border-radius: 7px;
}

QSplitter::handle {
    background: #25364c;
}

QScrollArea {
    border: none;
}

QScrollBar:vertical {
    background: #101722;
    width: 13px;
}

QScrollBar::handle:vertical {
    background: #36536f;
    border-radius: 5px;
    min-height: 25px;
}

QScrollBar:horizontal {
    background: #101722;
    height: 13px;
}

QScrollBar::handle:horizontal {
    background: #36536f;
    border-radius: 5px;
    min-width: 25px;
}

QStatusBar {
    background: #172535;
    color: #86efac;
}

QGraphicsView {
    border: 1px solid #3a4e67;
}

QProgressBar {
    border: 1px solid #385574;
    border-radius: 4px;
    text-align: center;
}

QProgressBar::chunk {
    background: #0284c7;
}
"""


def exception_handler(exc_type, value, tb):
    message = "".join(
        traceback.format_exception(
            exc_type, value, tb
        )
    )

    try:
        error_dir = Path(
            QStandardPaths.writableLocation(
                QStandardPaths.AppLocalDataLocation
            )
        )

        error_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        error_file = (
            error_dir
            / "DefectVision_Error.txt"
        )

        error_file.write_text(
            message,
            encoding="utf-8-sig",
        )

    except Exception:
        pass

    QMessageBox.critical(
        None,
        "DefectVision — ошибка",
        message[-3500:],
    )


if __name__ == "__main__":
    app = QApplication(sys.argv)

    app.setApplicationName("DefectVision")
    app.setOrganizationName("DefectVisionNDT")

    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    sys.excepthook = exception_handler

    window = DefectVision()
    window.showMaximized()

    sys.exit(app.exec())
