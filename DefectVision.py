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
import threading
import re

from pathlib import Path
from datetime import datetime
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pydicom
import tifffile

from PySide6.QtCore import (
    Qt, QTimer, Signal, QStandardPaths, QSize,
    QRectF, QPointF, QEvent
)

from PySide6.QtGui import (
    QImage, QPixmap, QColor, QPen, QPainter,
    QShortcut, QKeySequence, QTextDocument,
    QPdfWriter, QIcon
)

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QFormLayout, QPushButton, QLabel,
    QListWidget, QListWidgetItem, QListView,
    QFileDialog, QSlider, QSpinBox,
    QDoubleSpinBox, QCheckBox, QComboBox,
    QLineEdit, QMessageBox, QGroupBox,
    QScrollArea, QPlainTextEdit, QSplitter,
    QTabWidget, QAbstractSpinBox, QInputDialog,
    QDialog
)


VERSION = "1.5.0"
APP_NAME = "RedUsersLab"
SUBTITLE = "Industrial Digital Radiography"

DCM_FORMATS = {".dcm", ".dicom", ".diconde"}

FORMATS = DCM_FORMATS | {
    ".tif", ".tiff", ".png",
    ".bmp", ".jpg", ".jpeg"
}

MAX_EXPOSURES = 500
MAX_PIXELS = 40000000
MAX_META = 2 * 1024 * 1024
CACHE_BYTES = 256 * 1024 * 1024

EXPLICIT_LE = "1.2.840.10008.1.2.1"

GRAY_SEQUENCE = (0x2020, 0x0110)
ITEM = (0xFFFE, 0xE000)
ITEM_END = (0xFFFE, 0xE00D)
SEQ_END = (0xFFFE, 0xE0DD)
PIXEL_TAG = (0x7FE0, 0x0010)

LONG_VR = {
    "OB", "OD", "OF", "OL", "OV", "OW",
    "SQ", "SV", "UC", "UN", "UR", "UT", "UV"
}

ALL_VR = LONG_VR | {
    "AE", "AS", "AT", "CS", "DA", "DS",
    "DT", "FD", "FL", "IS", "LO", "LT",
    "PN", "SH", "SL", "SS", "ST", "TM",
    "UI", "UL", "US"
}

cv2.setNumThreads(max(1, min(4, os.cpu_count() or 2)))
cv2.ocl.setUseOpenCL(False)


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
    "rotation": 0
}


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
    "DETAIL",
    "SOFT",
    "DR Adaptive"
]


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
    "DETAIL": (12, 120, 1900, 4000, 15, 4, 6),
    "SOFT": (13, 128, 1900, 4400, 4, 22, 3),
    "DR Adaptive": (14, 120, 1900, 4200, 10, 8, 5)
}


DEFECT_TYPES = [
    "Aa — отдельная пора",
    "Ab — цепочка пор",
    "Ac — скопление пор",
    "Ba — шлаковое включение",
    "Bb — цепочка включений",
    "Bc — скопление включений",
    "Ca — вольфрамовое включение",
    "Cb — цепочка включений",
    "Cc — скопление включений",
    "Da — непровар корня",
    "Db — непровар между валиками",
    "Dc — непровар по разделке",
    "Ea — продольная трещина",
    "Eb — поперечная трещина",
    "Ec — разветвлённая трещина",
    "Fa — вогнутость корня",
    "Fb — выпуклость корня",
    "Fc — подрез",
    "Fd — смещение кромок",
    "O — окисное включение",
    "WELD — область шва",
    "IQI — эталон",
    "MARK — маркировка",
    "RULER — мерник",
    "ARTIFACT — артефакт",
    "CLEAR — проверенный участок без индикаций",
    "OTHER — другое"
]


NORM_GROUPS = [
    "I А, Б, В / II А, Б, В / III Б",
    "III В",
    "IV Б, В / V В"
]


NORM_TABLE = [
    [
        (3, 0.5, 1.0, 2.0, 3.0),
        (5, 0.6, 1.2, 2.5, 4.0),
        (8, 0.8, 1.5, 3.0, 5.0),
        (11, 1.0, 2.0, 4.0, 6.0),
        (14, 1.2, 2.5, 5.0, 8.0),
        (20, 1.5, 3.0, 6.0, 10.0),
        (26, 2.0, 4.0, 8.0, 12.0),
        (34, 2.5, 5.0, 10.0, 15.0),
        (float("inf"), 3.0, 6.0, 10.0, 20.0)
    ],
    [
        (3, 0.6, 2.0, 3.0, 6.0),
        (5, 0.8, 2.5, 4.0, 8.0),
        (8, 1.0, 3.0, 5.0, 10.0),
        (11, 1.2, 3.5, 6.0, 12.0),
        (14, 1.5, 5.0, 8.0, 15.0),
        (20, 2.0, 6.0, 10.0, 20.0),
        (26, 2.5, 8.0, 12.0, 25.0),
        (34, 2.5, 8.0, 12.0, 30.0),
        (45, 3.0, 10.0, 15.0, 30.0),
        (float("inf"), 3.5, 12.0, 15.0, 40.0)
    ],
    [
        (3, 0.8, 3.0, 5.0, 8.0),
        (5, 1.0, 4.0, 6.0, 10.0),
        (8, 1.2, 5.0, 7.0, 12.0),
        (11, 1.5, 6.0, 9.0, 15.0),
        (14, 2.0, 8.0, 12.0, 20.0),
        (20, 2.5, 10.0, 15.0, 25.0),
        (26, 3.0, 12.0, 20.0, 30.0),
        (34, 3.5, 12.0, 20.0, 35.0),
        (45, 4.0, 15.0, 25.0, 40.0),
        (float("inf"), 4.5, 15.0, 30.0, 45.0)
    ]
]


def now():
    return datetime.now().isoformat(timespec="seconds")


def file_stamp(path):
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns


def verify_source(path, stamp):
    if file_stamp(path) != stamp:
        raise ValueError(
            "Исходный файл изменён. Откройте его заново."
        )


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(
        obj, ensure_ascii=False, indent=2, allow_nan=False
    )
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def make_frame_record():
    return {
        "settings": dict(DEFAULT_SETTINGS),
        "notes": "",
        "lines": [],
        "scale": 0.0,
        "reviewed": False,
        "recheck": False,
        "roi": None,
        "window": None,
        "annotations": []
    }


def tag_bytes(group, element):
    return struct.pack("<HH", group, element)


def read_element(data, pos, limit):
    if pos < 0 or pos + 8 > limit:
        raise ValueError(f"Неполный DICOM-элемент @{pos}")

    group, element = struct.unpack_from("<HH", data, pos)
    tag = (group, element)

    if group == 0xFFFE:
        vr = "ITEM"
        length = struct.unpack_from("<I", data, pos + 4)[0]
        start = pos + 8
    else:
        vr = bytes(data[pos + 4:pos + 6]).decode(
            "ascii", errors="replace"
        )

        if vr not in ALL_VR:
            raise ValueError(f"Неизвестный VR {vr} @{pos}")

        if vr in LONG_VR:
            if pos + 12 > limit:
                raise ValueError("Повреждён длинный VR")

            if data[pos + 6:pos + 8] != b"\x00\x00":
                raise ValueError("Неверные резервные байты VR")

            length = struct.unpack_from("<I", data, pos + 8)[0]
            start = pos + 12
        else:
            length = struct.unpack_from("<H", data, pos + 6)[0]
            start = pos + 8

    undefined = length == 0xFFFFFFFF
    end = None if undefined else start + length

    if not undefined and end > limit:
        raise ValueError(f"Элемент за пределами файла @{pos}")

    return {
        "tag": tag,
        "vr": vr,
        "pos": pos,
        "start": start,
        "length": length,
        "end": end,
        "undefined": undefined
    }


def element_text(data, el):
    if el["undefined"] or el["length"] > 256:
        raise ValueError("Недопустимое текстовое поле")

    return bytes(
        data[el["start"]:el["end"]]
    ).decode(
        "ascii", errors="replace"
    ).strip("\x00 ")


def read_spacing(value):
    if value is None:
        return None

    try:
        values = (
            value.split("\\")
            if isinstance(value, str)
            else list(value)
        )

        if len(values) != 2:
            return None

        a, b = float(values[0]), float(values[1])

        if (
            math.isfinite(a)
            and math.isfinite(b)
            and a > 0 and b > 0
        ):
            return [a, b]
    except Exception:
        pass

    return None


def find_technical_fields(data, start, end):
    definitions = {
        (0x0018, 0x1164): ("detector", "DS"),
        (0x0028, 0x0002): ("samples", "US"),
        (0x0028, 0x0004): ("photo", "CS"),
        (0x0028, 0x0008): ("frames", "IS"),
        (0x0028, 0x0010): ("height", "US"),
        (0x0028, 0x0011): ("width", "US"),
        (0x0028, 0x0030): ("spacing", "DS"),
        (0x0028, 0x0100): ("allocated", "US"),
        (0x0028, 0x0101): ("stored", "US"),
        (0x0028, 0x0102): ("high", "US"),
        (0x0028, 0x0103): ("signed", "US"),
        (0x0028, 0x1052): ("intercept", "DS"),
        (0x0028, 0x1053): ("slope", "DS"),
        (0x0028, 0x2110): ("lossy", "CS")
    }

    result = {}

    for tag, (name, vr) in definitions.items():
        signature = tag_bytes(*tag) + vr.encode("ascii")
        pos = start
        found = []

        while True:
            pos = data.find(signature, pos, end)

            if pos < 0:
                break

            try:
                el = read_element(data, pos, end)

                if (
                    not el["undefined"]
                    and el["length"] <= 128
                    and el["vr"] == vr
                ):
                    if vr == "US" and el["length"] == 2:
                        value = struct.unpack_from(
                            "<H", data, el["start"]
                        )[0]
                        found.append(value)

                    elif vr != "US":
                        found.append(element_text(data, el))
            except Exception:
                pass

            pos += len(signature)

        if len(found) > 1:
            raise ValueError(
                f"Неоднозначное техническое поле: {name}"
            )

        if found:
            result[name] = found[0]

    return result


def validate_geometry(height, width):
    if height <= 0 or width <= 0:
        raise ValueError("Некорректные размеры изображения")

    if height * width > MAX_PIXELS:
        raise ValueError("Превышен предел пикселей одного кадра")


def build_dissoft_index(path, diagnostic):
    with open(path, "rb") as source:
        if os.fstat(source.fileno()).st_size < 144:
            return None

        with mmap.mmap(
            source.fileno(), 0, access=mmap.ACCESS_READ
        ) as data:
            size = len(data)

            if data[128:132] != b"DICM":
                return None

            diagnostic.append("DICM @128")

            pos = 132
            syntax = None
            declared_end = None

            while pos + 8 <= size:
                group = struct.unpack_from("<H", data, pos)[0]

                if group != 0x0002:
                    break

                el = read_element(data, pos, size)

                if el["undefined"]:
                    raise ValueError("Некорректный метазаголовок")

                if el["tag"] == (0x0002, 0x0000):
                    if el["length"] == 4:
                        declared_end = el["end"] + struct.unpack_from(
                            "<I", data, el["start"]
                        )[0]

                if el["tag"] == (0x0002, 0x0010):
                    syntax = element_text(data, el)

                pos = el["end"]

            diagnostic.append(f"Transfer Syntax: {syntax}")
            diagnostic.append(f"Конец File Meta: {pos}")

            if syntax != EXPLICIT_LE:
                return None

            if declared_end is not None and declared_end != pos:
                raise ValueError(
                    "Длина метазаголовка не совпадает"
                )

            sequence = None
            ratio = None

            for _ in range(2000):
                if pos + 8 > size:
                    break

                el = read_element(data, pos, size)

                if el["tag"] == GRAY_SEQUENCE:
                    if el["vr"] != "SQ":
                        raise ValueError("Ожидалась SQ")
                    sequence = el
                    break

                if el["tag"] == (0x0028, 0x2112):
                    ratio = element_text(data, el)

                if el["tag"] == PIXEL_TAG:
                    return None

                if el["undefined"]:
                    return None

                pos = el["end"]

            if sequence is None:
                return None

            diagnostic.append(
                f"Basic Grayscale Image Sequence @{sequence['pos']}"
            )

            diagnostic.append(
                "Специализированное чтение вложенных Item."
            )

            diagnostic.append(
                "Внутренние служебные SQ полностью не разбираются."
            )

            seq_limit = (
                size if sequence["undefined"]
                else sequence["end"]
            )

            pos = sequence["start"]
            frames = []
            closed = False

            signature = tag_bytes(*PIXEL_TAG) + b"OW\x00\x00"

            while pos < seq_limit:
                item = read_element(data, pos, seq_limit)

                if item["tag"] == SEQ_END:
                    if not sequence["undefined"]:
                        raise ValueError(
                            "Неожиданный разделитель SQ"
                        )

                    if item["length"] not in (0, 0xFFFFFFFF):
                        raise ValueError("Некорректный конец SQ")

                    diagnostic.append(
                        f"SQ END @{pos}, LEN={item['length']}"
                    )

                    pos += 8
                    closed = True
                    break

                if item["tag"] != ITEM:
                    raise ValueError(
                        f"Ожидался Item экспозиции @{pos}"
                    )

                if len(frames) >= MAX_EXPOSURES:
                    raise ValueError(
                        f"Больше {MAX_EXPOSURES} экспозиций. "
                        "Частичное открытие запрещено."
                    )

                item_limit = (
                    seq_limit if item["undefined"]
                    else item["end"]
                )

                meta_end = min(
                    item_limit, item["start"] + MAX_META
                )

                pixel_pos = data.find(
                    signature, item["start"], meta_end
                )

                if pixel_pos < 0:
                    raise ValueError(
                        f"Не найден Pixel Data OW "
                        f"экспозиции {len(frames) + 1}"
                    )

                pixel = read_element(
                    data, pixel_pos, item_limit
                )

                if (
                    pixel["undefined"]
                    or pixel["vr"] != "OW"
                    or pixel["tag"] != PIXEL_TAG
                ):
                    raise ValueError("Неподдерживаемый Pixel Data")

                fields = find_technical_fields(
                    data, item["start"], pixel_pos
                )

                required = [
                    "width", "height", "samples",
                    "photo", "allocated", "stored",
                    "high", "signed"
                ]

                for name in required:
                    if name not in fields:
                        raise ValueError(
                            f"Не найдено обязательное поле {name}"
                        )

                width = int(fields["width"])
                height = int(fields["height"])

                validate_geometry(height, width)

                if (
                    fields["samples"] != 1
                    or int(fields.get("frames", "1")) != 1
                    or fields["allocated"] != 16
                    or fields["stored"] != 16
                    or fields["high"] != 15
                    or fields["signed"] != 0
                ):
                    raise ValueError(
                        "Неподдерживаемое представление "
                        "пикселей Дисофт"
                    )

                photo = fields["photo"]

                if photo not in ("MONOCHROME1", "MONOCHROME2"):
                    raise ValueError("Неподдерживаемая фотометрия")

                if pixel["length"] != width * height * 2:
                    raise ValueError(
                        "Размер Pixel Data не соответствует "
                        "геометрии экспозиции"
                    )

                frame = {
                    "kind": "dissoft",
                    "width": width,
                    "height": height,
                    "offset": pixel["start"],
                    "length": pixel["length"],
                    "photo": photo,
                    "bits": 16,
                    "spacing": read_spacing(
                        fields.get("spacing")
                    ),
                    "detector": read_spacing(
                        fields.get("detector")
                    ),
                    "ratio": ratio,
                    "slope": fields.get("slope"),
                    "intercept": fields.get("intercept"),
                    "lossy": fields.get("lossy")
                }

                frames.append(frame)

                diagnostic.append(
                    f"Экспозиция {len(frames)}: "
                    f"{width}x{height}; "
                    f"Pixel Data [{pixel['start']},"
                    f"{pixel['end']}); "
                    f"{photo}; "
                    f"spacing={frame['spacing']}; "
                    f"detector={frame['detector']}; "
                    f"lossy={frame['lossy']}; "
                    f"ratio={ratio}; "
                    f"slope={frame['slope']}; "
                    f"intercept={frame['intercept']}"
                )

                pos = pixel["end"]

                if item["undefined"]:
                    delim = read_element(
                        data, pos, seq_limit
                    )

                    if (
                        delim["tag"] != ITEM_END
                        or delim["length"] not in (0, 0xFFFFFFFF)
                    ):
                        raise ValueError(
                            f"Некорректный конец Item @{pos}"
                        )

                    pos += 8

                elif pos != item_limit:
                    raise ValueError(
                        "Неожиданные данные после Pixel Data"
                    )

            if not sequence["undefined"] and pos == seq_limit:
                closed = True

            if not closed:
                raise ValueError("Последовательность не завершена")

            if not frames:
                raise ValueError("Нет экспозиций")

            diagnostic.append(f"Остаток после SQ: {size - pos}")
            diagnostic.append(f"Всего экспозиций: {len(frames)}")

            return frames


def build_index(path, diagnostic):
    path = Path(path)
    ext = path.suffix.lower()

    if ext in DCM_FORMATS:
        frames = build_dissoft_index(path, diagnostic)

        if frames is not None:
            return frames

        diagnostic.append("Стандартное чтение DICOM")

        ds = pydicom.dcmread(
            str(path), stop_before_pixels=True
        )

        height = int(getattr(ds, "Rows", 0))
        width = int(getattr(ds, "Columns", 0))

        validate_geometry(height, width)

        count = int(getattr(ds, "NumberOfFrames", 1))
        photo = str(getattr(ds, "PhotometricInterpretation", ""))

        if not 1 <= count <= MAX_EXPOSURES:
            raise ValueError("Недопустимое количество кадров")

        if int(getattr(ds, "SamplesPerPixel", 0)) != 1:
            raise ValueError("Поддерживаются монохромные DICOM")

        if photo not in ("MONOCHROME1", "MONOCHROME2"):
            raise ValueError("Неподдерживаемая фотометрия")

        return [
            {
                "kind": "dicom",
                "index": i,
                "width": width,
                "height": height,
                "bits": int(getattr(ds, "BitsStored", 0)),
                "photo": photo,
                "spacing": read_spacing(
                    getattr(ds, "PixelSpacing", None)
                ),
                "detector": read_spacing(
                    getattr(ds, "ImagerPixelSpacing", None)
                )
            }
            for i in range(count)
        ]

    if ext in (".tif", ".tiff"):
        frames = []

        with tifffile.TiffFile(str(path)) as tif:
            for i, page in enumerate(tif.pages):
                if i >= MAX_EXPOSURES:
                    raise ValueError("Слишком много TIFF-страниц")

                if len(page.shape) != 2:
                    raise ValueError(
                        "Поддерживается только монохромный TIFF"
                    )

                height, width = page.shape
                validate_geometry(height, width)

                if int(page.photometric) not in (0, 1):
                    raise ValueError(
                        "Неподдерживаемая фотометрия TIFF"
                    )

                frames.append({
                    "kind": "tiff",
                    "index": i,
                    "height": int(height),
                    "width": int(width),
                    "bits": int(page.dtype.itemsize * 8),
                    "photo": (
                        "MONOCHROME1"
                        if int(page.photometric) == 0
                        else "MONOCHROME2"
                    ),
                    "spacing": None,
                    "detector": None
                })

        if not frames:
            raise ValueError("Пустой TIFF")

        return frames

    if ext not in FORMATS:
        raise ValueError("Формат не поддерживается")

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError("Не удалось прочитать изображение")

    height, width = image.shape[:2]
    validate_geometry(height, width)

    return [{
        "kind": "image",
        "index": 0,
        "width": width,
        "height": height,
        "bits": int(image.dtype.itemsize * 8),
        "photo": "MONOCHROME2",
        "spacing": None,
        "detector": None
    }]


def load_frame(path, frame):
    kind = frame["kind"]

    if kind == "dissoft":
        with open(path, "rb") as source:
            source.seek(frame["offset"])
            block = source.read(frame["length"])

        if len(block) != frame["length"]:
            raise ValueError("Неполный блок Pixel Data")

        raw = np.frombuffer(
            block, dtype="<u2"
        ).reshape(
            frame["height"], frame["width"]
        ).copy()

    elif kind == "dicom":
        from pydicom.pixels import pixel_array

        raw = pixel_array(
            str(path), index=frame["index"]
        )

    elif kind == "tiff":
        with tifffile.TiffFile(str(path)) as tif:
            raw = tif.pages[frame["index"]].asarray()

    else:
        raw = cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED
        )

        if raw is None:
            raise ValueError("Не удалось декодировать изображение")

        if raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

    if (
        raw.ndim != 2
        or raw.size == 0
        or raw.size > MAX_PIXELS
        or raw.dtype.kind not in "uif"
    ):
        raise ValueError("Некорректный массив изображения")

    if raw.shape != (frame["height"], frame["width"]):
        raise ValueError("Геометрия кадра изменилась")

    if raw.dtype.kind == "f" and not np.isfinite(raw).all():
        raise ValueError("Изображение содержит NaN или Inf")

    raw = np.ascontiguousarray(raw)
    raw.setflags(write=False)

    return raw


def read_checked_frame(path, stamp, frame):
    verify_source(path, stamp)
    raw = load_frame(path, frame)
    verify_source(path, stamp)
    return raw


class RawCache:
    def __init__(self):
        self.items = OrderedDict()
        self.lock = threading.Lock()
        self.size = 0

    def get(self, path, stamp, index, frame):
        key = (str(path), stamp, index)

        verify_source(path, stamp)

        with self.lock:
            if key in self.items:
                raw = self.items.pop(key)
                self.items[key] = raw
                return raw

        raw = read_checked_frame(path, stamp, frame)

        with self.lock:
            if key not in self.items and raw.nbytes <= CACHE_BYTES:
                self.items[key] = raw
                self.size += raw.nbytes

                while self.size > CACHE_BYTES and self.items:
                    _, removed = self.items.popitem(last=False)
                    self.size -= removed.nbytes

        return raw


CACHE = RawCache()


def robust_limits(raw):
    sample = raw[::3, ::3]

    low, high = np.percentile(
        sample, [0.2, 99.8]
    )

    if high <= low:
        low = float(raw.min())
        high = float(raw.max())

    if high <= low:
        high = low + 1.0

    return float(low), float(high)


def normalize_raw(raw, photo, limits):
    low, high = limits
    span = max(1e-12, high - low)

    image = (raw.astype(np.float32) - low) / span

    if photo == "MONOCHROME1":
        image = 1.0 - image

    return image


def display8(image):
    return np.ascontiguousarray(
        np.clip(image * 255.0, 0, 255).astype(np.uint8)
    )


def background_map(image, radius):
    height, width = image.shape

    small = cv2.resize(
        image,
        (max(1, width // 5), max(1, height // 5)),
        interpolation=cv2.INTER_AREA
    )

    small = cv2.GaussianBlur(
        small, (0, 0), max(0.8, radius / 5.0)
    )

    return cv2.resize(
        small, (width, height),
        interpolation=cv2.INTER_LINEAR
    )


def limit_detail(detail, amount):
    return (
        detail * (1.0 - amount)
        + 0.06 * np.tanh(detail / 0.06) * amount
    )


def process_image(raw, photo, limits, settings, window=None):
    s = settings
    mode = int(s["mode"])

    image = normalize_raw(
        raw, photo, window if window else limits
    )

    noise = s["noise"] / 100.0

    if noise > 0:
        blur = cv2.GaussianBlur(
            image, (0, 0), 0.5 + noise * 1.8
        )
        image = image * (1.0 - noise) + blur * noise

    fine_gain = s["fine"] / 100.0
    medium_gain = s["medium"] / 100.0
    halo = s["halo"] / 100.0
    background = s["background"] / 100.0

    if mode in (1, 2, 3):
        strength = {1: 0.35, 2: 0.65, 3: 0.90}[mode]
        bg = background_map(image, 45)
        image = image - strength * bg + strength * 0.5

    elif mode == 4:
        bg = background_map(image, 65)
        mid = background_map(image, 15)

        image = (
            0.42
            + (image - mid) * 2.3
            + (mid - bg) * 1.75
            + (bg - 0.5) * 0.20
        )

    elif mode == 5:
        fine = cv2.GaussianBlur(image, (0, 0), 1.5)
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
        strength = float(np.clip(
            0.35 + image[::5, ::5].std() * 1.8,
            0.35, 0.90
        ))

        image = image - strength * (
            background_map(image, 50) - 0.5
        )

    elif mode == 7:
        smooth = cv2.GaussianBlur(image, (0, 0), 2.0)
        bg = background_map(image, 60)

        image = (
            0.5
            + (smooth - bg) * 1.5 * medium_gain
            + limit_detail(image - smooth, halo)
            * 1.6 * fine_gain
            + (bg - 0.5) * (1.0 - background)
        )

    elif mode == 8:
        fine = cv2.GaussianBlur(image, (0, 0), 1.8)
        middle = background_map(image, 18)
        broad = background_map(image, 85)

        image = (
            0.5
            + limit_detail(image - fine, halo)
            * 1.3 * fine_gain
            + (fine - middle) * 2.3 * medium_gain
            + (middle - broad) * 1.6
            + (broad - 0.5) * (1.0 - background)
        )

    elif mode == 9:
        fine = cv2.GaussianBlur(image, (0, 0), 1.3)
        middle = cv2.GaussianBlur(image, (0, 0), 4.5)
        broad = background_map(image, 35)
        base = background_map(image, 90)

        image = (
            0.5
            + limit_detail(image - fine, halo)
            * 1.55 * fine_gain
            + (fine - middle) * 2.0 * medium_gain
            + (middle - broad) * 1.65
            + (broad - base) * 1.15
            + (base - 0.5) * (1.0 - background)
        )

    elif mode == 10:
        bg = background_map(image, 65)
        mid = background_map(image, 11)

        image = (
            0.5
            + limit_detail(image - mid, halo)
            * 1.3 * fine_gain
            + (mid - bg) * 1.8 * medium_gain
            + (bg - 0.5) * (1.0 - background)
        )

    elif mode == 11:
        image = image - 0.55 * (
            background_map(image, 28) - 0.5
        )

    elif mode == 12:
        low = cv2.GaussianBlur(image, (0, 0), 1.8)
        bg = background_map(image, 40)

        image = (
            image - 0.45 * (bg - 0.5)
            + limit_detail(image - low, 0.75)
            * 0.8 * fine_gain
        )

    elif mode == 13:
        bg = background_map(image, 55)
        image = image - 0.55 * (bg - 0.5)

    elif mode == 14:
        bg = background_map(image, 65)
        mid = background_map(image, 16)
        fine = cv2.GaussianBlur(image, (0, 0), 1.6)

        image = (
            0.5
            + limit_detail(image - fine, 0.8)
            * 1.15 * fine_gain
            + (fine - mid) * 1.4 * medium_gain
            + (mid - bg) * 1.20
            + (bg - 0.5) * 0.35
        )

    if mode != 0:
        p1, p2 = robust_limits(image)

        image = (
            (image - (p1 + p2) * 0.5)
            / max(0.035, p2 - p1)
            + 0.5
        )

    shift = (s["shift"] - 1900) / 1900.0
    width = 2.0 ** ((s["width"] - 4500) / 2250.0)

    image = (
        (image - 0.5 - shift * 0.60)
        / width + 0.5
    )

    image = np.clip(image, 0.0, 1.0).astype(np.float32)

    local = s["local"] / 100.0

    if local > 0:
        if mode <= 5:
            data8 = np.rint(image * 255).astype(np.uint8)

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(12, 8)
            )

            enhanced = clahe.apply(
                data8
            ).astype(np.float32) / 255.0

        else:
            mean = cv2.blur(image, (41, 41))
            mean2 = cv2.blur(image * image, (41, 41))

            dev = np.sqrt(
                np.maximum(mean2 - mean * mean, 0.0)
            )

            gain = np.clip(
                0.08 / (dev + 0.015), 1.0, 2.5
            )

            enhanced = np.clip(
                mean + (image - mean) * gain,
                0.0, 1.0
            )

        image = image * (1.0 - local) + enhanced * local

    sharp = s["sharp"] / 100.0

    if sharp > 0:
        blurred = cv2.GaussianBlur(
            image, (0, 0), 1.35
        )

        detail = image - blurred

        if mode > 5:
            detail = limit_detail(detail, halo)

        image = image + detail * sharp

    gamma = 2.0 ** ((128 - s["gamma"]) / 85.0)

    image = np.power(
        np.clip(image, 0.0, 1.0),
        gamma
    )

    if s["negative"]:
        image = 1.0 - image

    return display8(image)


def load_bundle(path, stamp, index, frame):
    raw = CACHE.get(path, stamp, index, frame)
    limits = robust_limits(raw)

    original = display8(
        normalize_raw(raw, frame["photo"], limits)
    )

    stats = (
        float(raw.min()),
        float(raw.max()),
        float(raw.mean(dtype=np.float64))
    )

    return raw, limits, original, stats


def get_thumbnail(path, stamp, index, frame, settings):
    raw = CACHE.get(path, stamp, index, frame)

    limits = robust_limits(raw)

    height, width = raw.shape
    ratio = min(165 / width, 76 / height)

    small = cv2.resize(
        raw.astype(np.float32),
        (
            max(1, round(width * ratio)),
            max(1, round(height * ratio))
        ),
        interpolation=cv2.INTER_AREA
    )

    image = display8(
        normalize_raw(small, frame["photo"], limits)
    )

    if settings["flip_v"]:
        image = np.flipud(image)

    if settings["flip_h"]:
        image = np.fliplr(image)

    image = np.rot90(
        image, -int(settings["rotation"] // 90)
    )

    return np.ascontiguousarray(image)


def check_import(path, stamp):
    diagnostic = []
    frames = build_index(path, diagnostic)

    read_checked_frame(path, stamp, frames[0])

    return len(frames)


def analyze_raw(raw, sensitivity):
    source = raw.astype(np.float32)
    background = cv2.blur(source, (51, 51))
    difference = cv2.absdiff(source, background)

    span = max(
        1.0, float(source.max()) - float(source.min())
    )

    mask = (
        difference > span * sensitivity / 100.0
    ).astype(np.uint8)

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    boxes = []

    for i in range(1, count):
        x, y, width, height, area = map(int, stats[i])

        if 15 <= area <= 15000:
            boxes.append((x, y, width, height, area))

    boxes.sort(key=lambda x: x[4], reverse=True)

    return boxes[:300]


def source_diagnostic(
    path, stamp, frames, details,
    current_index, current_raw
):
    lines = [
        f"{APP_NAME} {VERSION}",
        SUBTITLE,
        f"Дата: {now()}",
        f"Файл: {Path(path).name}",
        f"Размер: {stamp[0]} байт",
        "",
        *details,
        ""
    ]

    verify_source(path, stamp)

    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(4 * 1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    lines.append(f"SHA-256 файла: {digest.hexdigest()}")
    lines.append("")

    success = 0
    hashes = set()

    for i, frame in enumerate(frames):
        try:
            raw = read_checked_frame(path, stamp, frame)

            block = raw.tobytes(order="C")

            digest = hashlib.sha256(
                block
            ).hexdigest()

            hashes.add(digest)

            lines.append(
                f"Экспозиция {i + 1}/{len(frames)}"
            )

            lines.append(
                f"Размер: {raw.shape[1]} x {raw.shape[0]}"
            )

            lines.append(f"dtype: {raw.dtype}")
            lines.append(f"MIN: {float(raw.min()):.6f}")
            lines.append(f"MAX: {float(raw.max()):.6f}")

            lines.append(
                f"MEAN: {raw.mean(dtype=np.float64):.6f}"
            )

            lines.append(
                f"STD: {raw.std(dtype=np.float64):.6f}"
            )

            lines.append(f"SHA-256 массива: {digest}")

            if frame["kind"] == "dissoft":
                with open(path, "rb") as source:
                    source.seek(frame["offset"])
                    check = source.read(frame["length"])

                same = check == block

                lines.append(
                    f"Совпадение Pixel Data: {same}"
                )

                if not same:
                    raise ValueError(
                        "Несовпадение с выбранным блоком"
                    )

            if i == current_index and current_raw is not None:
                same = np.array_equal(current_raw, raw)

                lines.append(
                    f"Совпадение с открытым кадром: {same}"
                )

                if not same:
                    raise ValueError(
                        "Открытый кадр не совпал"
                    )

            success += 1
            lines.append("Результат: OK")

        except Exception as exc:
            lines.append(f"ОШИБКА: {exc}")

        lines.append("")

    verify_source(path, stamp)

    lines.extend([
        f"Прочитано успешно: {success}/{len(frames)}",
        f"Различных SHA-256 массивов: {len(hashes)}",
        "",
        "Проверка подтверждает повторяемость чтения "
        "выбранных блоков, но не заменяет независимую "
        "валидацию формата и измерений."
    ])

    return "\n".join(lines)


def qimage_gray(array):
    array = np.ascontiguousarray(array)

    height, width = array.shape

    return QImage(
        array.data,
        width,
        height,
        array.strides[0],
        QImage.Format.Format_Grayscale8
    ).copy()


class ImageCanvas(QWidget):
    cursor_changed = Signal(int, int)
    selection = Signal(str, object)
    navigation = Signal()

    def __init__(self):
        super().__init__()

        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.image = None
        self.array = None

        self.zoom = 1.0
        self.center_x = 0.0
        self.center_y = 0.0

        self.flip_v = False
        self.flip_h = False
        self.rotation = 0

        self.tool = "pan"
        self.start = None
        self.last_mouse = None
        self.dragging = False
        self.hover = None

        self.lines = []
        self.roi = None
        self.annotations = []
        self.boxes = []

        self.lens = False
        self.lens_factor = 4

        self.smooth = False
        self.fitted = True

        self.scaled_cache = None
        self.scaled_size = None

    def clear(self):
        self.image = None
        self.array = None
        self.lines = []
        self.roi = None
        self.annotations = []
        self.boxes = []
        self.start = None
        self.scaled_cache = None
        self.update()

    def set_image(self, image):
        self.array = image
        self.image = qimage_gray(image)
        self.scaled_cache = None
        self.update()

    def set_tool(self, name):
        self.tool = name
        self.start = None
        self.dragging = False

        self.setCursor(
            Qt.CursorShape.OpenHandCursor
            if name == "pan"
            else Qt.CursorShape.CrossCursor
        )

        self.update()

    def orientation(self, settings):
        self.flip_v = settings["flip_v"]
        self.flip_h = settings["flip_h"]
        self.rotation = settings["rotation"]
        self.update()

    def apply_transform(self, painter):
        painter.translate(
            self.width() / 2.0,
            self.height() / 2.0
        )

        painter.rotate(self.rotation)

        painter.scale(
            -self.zoom if self.flip_h else self.zoom,
            -self.zoom if self.flip_v else self.zoom
        )

        painter.translate(-self.center_x, -self.center_y)

    def map_raw(self, point):
        dx = point.x() - self.width() / 2.0
        dy = point.y() - self.height() / 2.0

        angle = math.radians(-self.rotation)

        x = dx * math.cos(angle) - dy * math.sin(angle)
        y = dx * math.sin(angle) + dy * math.cos(angle)

        x /= -self.zoom if self.flip_h else self.zoom
        y /= -self.zoom if self.flip_v else self.zoom

        return QPointF(
            x + self.center_x,
            y + self.center_y
        )

    def inside(self, point):
        return (
            self.image is not None
            and 0 <= point.x() < self.image.width()
            and 0 <= point.y() < self.image.height()
        )

    def fit(self):
        if self.image is None:
            return

        width = self.image.width()
        height = self.image.height()

        self.center_x = width / 2.0
        self.center_y = height / 2.0

        if self.rotation % 180:
            width, height = height, width

        self.zoom = max(
            0.005,
            min(
                max(1, self.width() - 8) / width,
                max(1, self.height() - 8) / height
            )
        )

        self.fitted = True
        self.update()
        self.navigation.emit()

    def set_zoom(self, value):
        self.zoom = min(64.0, max(0.005, value))
        self.fitted = False
        self.update()
        self.navigation.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)

        if self.fitted and self.image is not None:
            self.fit()

    def wheelEvent(self, event):
        if self.image is None:
            return

        before = self.map_raw(event.position())

        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2

        self.zoom = max(
            0.005, min(64.0, self.zoom * factor)
        )

        after = self.map_raw(event.position())

        self.center_x += before.x() - after.x()
        self.center_y += before.y() - after.y()

        self.fitted = False
        self.update()
        self.navigation.emit()

    def mousePressEvent(self, event):
        if self.image is None:
            return

        self.setFocus()

        if event.button() == Qt.MouseButton.RightButton:
            self.start = None
            self.dragging = False
            self.update()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        point = self.map_raw(event.position())

        if self.tool == "pan":
            self.dragging = True
            self.last_mouse = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if not self.inside(point):
            return

        if self.tool == "line":
            if self.start is None:
                self.start = point
            else:
                line = [
                    self.start.x(), self.start.y(),
                    point.x(), point.y()
                ]

                self.start = None
                self.selection.emit("line", line)
        else:
            self.start = point
            self.dragging = True

        self.update()

    def mouseMoveEvent(self, event):
        if self.image is None:
            return

        self.hover = event.position()

        if self.dragging and self.tool == "pan":
            p1 = self.map_raw(self.last_mouse)
            p2 = self.map_raw(event.position())

            self.center_x += p1.x() - p2.x()
            self.center_y += p1.y() - p2.y()

            self.last_mouse = event.position()
            self.fitted = False
            self.navigation.emit()

        point = self.map_raw(event.position())

        if self.inside(point):
            self.cursor_changed.emit(
                int(point.x()), int(point.y())
            )

        if self.dragging or self.start is not None or self.lens:
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self.tool == "pan":
            self.dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return

        if (
            self.tool in ("roi", "annotation")
            and self.start is not None
            and self.image is not None
        ):
            point = self.map_raw(event.position())

            x0 = max(
                0,
                math.floor(min(self.start.x(), point.x()))
            )

            y0 = max(
                0,
                math.floor(min(self.start.y(), point.y()))
            )

            x1 = min(
                self.image.width(),
                math.ceil(max(self.start.x(), point.x()))
            )

            y1 = min(
                self.image.height(),
                math.ceil(max(self.start.y(), point.y()))
            )

            self.start = None
            self.dragging = False

            if x1 > x0 and y1 > y0:
                self.selection.emit(
                    self.tool, [x0, y0, x1, y1]
                )

        self.update()

    def draw_rect(self, painter, rect):
        x0, y0, x1, y1 = rect

        painter.drawRect(
            QRectF(x0, y0, x1 - x0, y1 - y0)
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#050607"))

        if self.image is None:
            painter.setPen(QColor("#788493"))

            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "RedUsersLab\nОткройте снимок"
            )

            painter.end()
            return

        painter.save()
        self.apply_transform(painter)

        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            self.smooth and self.zoom > 1.0
        )

        target = QRectF(
            0, 0,
            self.image.width(),
            self.image.height()
        )

        if self.zoom < 0.98 and self.array is not None:
            size = (
                max(1, round(self.image.width() * self.zoom)),
                max(1, round(self.image.height() * self.zoom))
            )

            if (
                self.scaled_cache is None
                or self.scaled_size != size
            ):
                small = cv2.resize(
                    self.array, size,
                    interpolation=cv2.INTER_AREA
                )

                self.scaled_cache = qimage_gray(small)
                self.scaled_size = size

            painter.drawImage(target, self.scaled_cache)
        else:
            painter.drawImage(target, self.image)

        if getattr(self, "split_enabled", False):
            self.draw_reference(painter, target)

        def pen(color, width=1):
            value = QPen(QColor(color))
            value.setWidthF(width)
            value.setCosmetic(True)
            painter.setPen(value)

        pen("#36e4e4", 1.5)

        for line in self.lines:
            x1, y1, x2, y2 = line

            painter.drawLine(
                QPointF(x1, y1),
                QPointF(x2, y2)
            )

        if self.roi:
            pen("#ffdb45", 1.5)
            self.draw_rect(painter, self.roi)

        for annotation in self.annotations:
            pen(
                "#4ade80"
                if annotation.get("confirmed")
                else "#ff9f43",
                1.5
            )
            self.draw_rect(painter, annotation["bbox"])

        pen("#ef4444", 1.5)

        for x, y, width, height, area in self.boxes:
            painter.drawRect(QRectF(x, y, width, height))

        if self.start is not None and self.hover is not None:
            point = self.map_raw(self.hover)
            pen("#fff176", 1.5)

            if self.tool == "line":
                painter.drawLine(self.start, point)
            else:
                painter.drawRect(
                    QRectF(self.start, point).normalized()
                )

        painter.restore()

        if self.lens and self.hover is not None:
            point = self.map_raw(self.hover)

            if self.inside(point):
                size = min(
                    220,
                    max(60, self.width() // 3),
                    max(60, self.height() // 3)
                )

                painter.save()

                cx = self.width() - size / 2 - 12
                cy = size / 2 + 12

                rect = QRectF(
                    cx - size / 2, cy - size / 2,
                    size, size
                )

                painter.fillRect(rect, QColor("#000000"))
                painter.setClipRect(rect)
                painter.translate(cx, cy)
                painter.rotate(self.rotation)

                factor = self.lens_factor

                painter.scale(
                    -factor if self.flip_h else factor,
                    -factor if self.flip_v else factor
                )

                painter.translate(-point.x(), -point.y())
                source = self.image
                if (getattr(self, "split_enabled", False) and self.has_split()
                        and self.hover.x() < self.split_x()):
                    source = self.split_reference.image
                painter.drawImage(QPointF(0, 0), source)

                painter.restore()

                pen("#ef4444", 2)
                painter.drawRect(rect)

        painter.end()


class HistogramWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(130)
        self.values = None

    def set_data(self, array):
        if array is None or array.size == 0:
            self.values = None
        else:
            hist, _ = np.histogram(array, bins=256)
            self.values = np.log1p(hist.astype(np.float64))

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b0e12"))

        if self.values is not None:
            maximum = max(1.0, float(self.values.max()))
            painter.setPen(QColor("#cbd5e1"))

            for i, value in enumerate(self.values):
                x = int(i * self.width() / 256)
                height = int(
                    value / maximum * (self.height() - 6)
                )

                painter.drawLine(
                    x, self.height(),
                    x, self.height() - height
                )

        painter.end()


class RedUsersLab(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            f"{APP_NAME} {VERSION} — {SUBTITLE}"
        )

        self.resize(1500, 900)

        self.data_dir = Path(
            QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.AppLocalDataLocation
            )
        ) / "records"

        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.pool = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="RUL"
        )

        self.background_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="RUL-Background"
        )

        self.jobs = []

        self.path = None
        self.stamp = None
        self.frames = []
        self.record = None
        self.record_path = None
        self.index = -1
        self.raw = None
        self.original = None
        self.processed = None
        self.limits = None
        self.stats = None
        self.diagnostic = []
        self.settings = dict(DEFAULT_SETTINGS)

        self.file_token = 0
        self.frame_token = 0
        self.render_token = 0

        self.render_future = None
        self.load_future = None

        self.loading_ui = False
        self.space_held = False
        self.previous_geometry = None

        self.watch_dir = None
        self.watch_states = {}
        self.watch_imported = {}
        self.watch_pending = set()
        self.watch_failed = {}

        self.thumb_queue = []
        self.thumb_busy = False

        self.known_files = {}
        self.controls = {}
        self.card_fields = {}

        self.create_ui()
        self.create_shortcuts()

        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll_jobs)
        self.poll_timer.start(30)

        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(self.render)

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self.save_record)

        self.watch_timer = QTimer(self)
        self.watch_timer.timeout.connect(self.check_folder)
        self.watch_timer.start(3000)

        self.thumb_timer = QTimer(self)
        self.thumb_timer.timeout.connect(self.next_thumbnail)
        self.thumb_timer.start(100)

        QApplication.instance().installEventFilter(self)

        self.statusBar().showMessage(
            "Готово. Откройте DCM или папку со снимками."
        )

    def submit(self, function, arguments, success, failure=None,
               background=False):
        pool = self.background_pool if background else self.pool

        future = pool.submit(function, *arguments)

        self.jobs.append(
            (future, success, failure)
        )

        return future

    def poll_jobs(self):
        for job in self.jobs.copy():
            future, success, failure = job

            if not future.done():
                continue

            self.jobs.remove(job)

            if future.cancelled():
                continue

            try:
                result = future.result()
            except Exception as exc:
                if failure:
                    failure(str(exc))
                else:
                    self.statusBar().showMessage(str(exc))
                continue

            try:
                success(result)
            except Exception:
                message = traceback.format_exc()
                self.error(message)

    def error(self, message):
        QMessageBox.critical(
            self, APP_NAME, str(message)
        )

    def info_message(self, message):
        QMessageBox.information(
            self, APP_NAME, str(message)
        )

    def button(self, text, function):
        button = QPushButton(text)

        button.clicked.connect(
            lambda checked=False: function()
        )

        return button

    def row(self, layout, *widgets):
        line = QHBoxLayout()
        line.setSpacing(5)

        for widget in widgets:
            line.addWidget(widget)

        layout.addLayout(line)

    def label(self, text=""):
        widget = QLabel(text)
        widget.setWordWrap(True)
        widget.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        return widget

    def scroll_tab(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(7)

        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)

        return layout

    def create_ui(self):
        root = QWidget()
        self.setCentralWidget(root)

        main = QVBoxLayout(root)
        main.setContentsMargins(8, 6, 8, 6)
        main.setSpacing(6)

        header = QHBoxLayout()

        brand = QLabel(
            '<span style="font-size:21px;'
            'font-weight:700;color:#f3f4f6;">'
            'Red<span style="color:#ef4444;">Users</span>'
            'Lab</span>'
            '<span style="color:#94a3b8;">'
            f' &nbsp; {VERSION}</span>'
        )

        header.addWidget(brand)

        subtitle = QLabel(SUBTITLE)
        subtitle.setStyleSheet("color:#8b98a9;")
        header.addWidget(subtitle)

        header.addStretch()

        self.watch_status = QLabel("Автоимпорт выключен")
        header.addWidget(self.watch_status)

        main.addLayout(header)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(4)

        buttons = [
            ("Открыть", self.open_files),
            ("Папка", self.open_folder),
            ("Автоимпорт", self.start_watch),
            ("Стоп", self.stop_watch),
            ("Вписать", self.fit_view),
            ("1:1", lambda: self.view.set_zoom(1.0)),
            ("Лента", self.toggle_strip),
            ("Сравнение", self.toggle_compare),
            ("Анализ", self.analyze),
            ("PDF", self.export_pdf),
            ("Диагностика", self.export_diagnostic)
        ]

        for text, function in buttons:
            toolbar.addWidget(self.button(text, function))

        main.addLayout(toolbar)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(self.splitter, 1)

        self.left_panel = QWidget()

        left = QVBoxLayout(self.left_panel)
        left.setContentsMargins(4, 4, 4, 4)

        left.addWidget(QLabel("ФАЙЛЫ / СТЫКИ"))

        self.files = QListWidget()
        self.files.currentItemChanged.connect(
            self.select_file
        )
        left.addWidget(self.files, 2)

        left.addWidget(QLabel("ЭКСПОЗИЦИИ"))

        self.exposures = QListWidget()
        self.exposures.currentRowChanged.connect(
            self.select_frame
        )

        left.addWidget(self.exposures, 3)

        self.row(
            left,
            self.button("◀", lambda: self.step(-1)),
            self.button("▶", lambda: self.step(1)),
            self.button("Не просмотр.", self.next_unreviewed)
        )

        self.reviewed = QCheckBox("Просмотрено")
        self.recheck = QCheckBox("Повторная проверка")

        self.reviewed.toggled.connect(self.flags_changed)
        self.recheck.toggled.connect(self.flags_changed)

        left.addWidget(self.reviewed)
        left.addWidget(self.recheck)

        self.keep_view = QCheckBox("Сохранять масштаб")
        self.keep_view.setChecked(True)

        left.addWidget(self.keep_view)

        self.progress_label = self.label("Просмотрено: 0 / 0")
        left.addWidget(self.progress_label)

        self.source_info = self.label()
        left.addWidget(self.source_info)

        self.splitter.addWidget(self.left_panel)

        center_widget = QWidget()
        center = QVBoxLayout(center_widget)
        center.setContentsMargins(3, 3, 3, 3)

        self.title_label = self.label("Снимок не открыт")
        self.title_label.setStyleSheet(
            "font-weight:600;color:#e2e8f0;"
        )

        center.addWidget(self.title_label)

        self.compare_splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        self.view = ImageCanvas()
        self.compare_view = ImageCanvas()

        self.compare_splitter.addWidget(self.view)
        self.compare_splitter.addWidget(self.compare_view)

        self.compare_view.hide()

        self.view.cursor_changed.connect(self.show_cursor)
        self.compare_view.cursor_changed.connect(self.show_cursor)

        self.view.selection.connect(self.on_selection)
        self.view.navigation.connect(self.sync_compare)
        self.compare_view.navigation.connect(self.sync_main)

        center.addWidget(self.compare_splitter, 1)

        self.cursor_label = self.label("X: —    Y: —    GV: —")
        center.addWidget(self.cursor_label)

        self.row(
            center,
            self.button("Рука", lambda: self.tool("pan")),
            self.button("Линейка", lambda: self.tool("line")),
            self.button("ROI", lambda: self.tool("roi")),
            self.button(
                "Разметка", lambda: self.tool("annotation")
            ),
            self.button("↕", lambda: self.flip("flip_v")),
            self.button("↔", lambda: self.flip("flip_h")),
            self.button("↶", lambda: self.rotate(-90)),
            self.button("↷", lambda: self.rotate(90))
        )

        self.lens = QCheckBox("Лупа")
        self.lens.toggled.connect(self.update_lens)

        self.lens_factor = QComboBox()
        self.lens_factor.addItems(["2", "4", "8", "16"])
        self.lens_factor.setCurrentText("4")

        self.lens_factor.currentTextChanged.connect(
            self.update_lens
        )

        self.smooth = QCheckBox("Плавное увеличение")
        self.smooth.toggled.connect(self.update_lens)

        self.row(
            center,
            self.lens, self.lens_factor, self.smooth,
            self.button("Сброс ориентации", self.reset_orientation)
        )

        self.strip = QListWidget()
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(165, 76))
        self.strip.setGridSize(QSize(182, 108))
        self.strip.setFixedHeight(135)

        self.strip.currentRowChanged.connect(
            self.strip_selected
        )

        self.strip.hide()
        center.addWidget(self.strip)

        self.splitter.addWidget(center_widget)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(270)

        self.splitter.addWidget(self.tabs)

        self.splitter.setSizes([235, 950, 350])
        self.splitter.setStretchFactor(1, 1)

        self.create_processing_tab()
        self.create_measurement_tab()
        self.create_joint_tab()
        self.create_rules_tab()
        self.create_annotation_tab()

    def create_processing_tab(self):
        layout = self.scroll_tab("Обработка")

        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.currentIndexChanged.connect(self.mode_changed)
        layout.addWidget(self.mode)

        grid = QGridLayout()
        grid.setSpacing(4)

        for i, name in enumerate(PROFILES):
            button = self.button(
                name, lambda n=name: self.apply_profile(n)
            )

            grid.addWidget(button, i // 2, i % 2)

        layout.addLayout(grid)

        self.negative = QCheckBox("Негатив")
        self.negative.toggled.connect(self.negative_changed)

        layout.addWidget(self.negative)

        ranges = [
            ("gamma", "Гамма", 0, 255),
            ("shift", "Сдвиг диапазона", 0, 3800),
            ("width", "Диапазон", 0, 9000),
            ("sharp", "Резкость", 0, 300),
            ("noise", "Шумоподавление", 0, 100),
            ("local", "Локальный контраст", 0, 100),
            ("fine", "Мелкие детали", 0, 250),
            ("medium", "Средние детали", 0, 250),
            ("halo", "Ограничение ореолов", 0, 100),
            ("background", "Выравнивание фона", 0, 100)
        ]

        for key, title, minimum, maximum in ranges:
            layout.addWidget(QLabel(title))

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(minimum, maximum)

            spin = QSpinBox()
            spin.setRange(minimum, maximum)
            spin.setFixedWidth(78)

            slider.setValue(DEFAULT_SETTINGS[key])
            spin.setValue(DEFAULT_SETTINGS[key])

            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)

            spin.valueChanged.connect(
                lambda value, k=key:
                self.control_changed(k, value)
            )

            self.controls[key] = (slider, spin)

            self.row(layout, slider, spin)

        layout.addWidget(
            self.button(
                "Применить ко всем экспозициям",
                self.apply_all
            )
        )

        self.row(
            layout,
            self.button("Сохранить профиль", self.save_profile),
            self.button("Загрузить", self.load_profile)
        )

        self.sensitivity = QSpinBox()
        self.sensitivity.setRange(1, 100)
        self.sensitivity.setValue(6)

        layout.addWidget(QLabel("Порог анализа, %"))
        layout.addWidget(self.sensitivity)

        layout.addWidget(self.label(
            "Анализ выделяет локальные перепады яркости. "
            "Это не нейросеть и не определение дефектов."
        ))

        layout.addStretch()

    def create_measurement_tab(self):
        layout = self.scroll_tab("Измерения")

        layout.addWidget(self.label(
            "Исходные значения GV до визуальной обработки"
        ))

        self.histogram = HistogramWidget()
        layout.addWidget(self.histogram)

        self.hist_label = self.label(
            "Гистограмма: весь кадр"
        )

        layout.addWidget(self.hist_label)

        self.roi_info = self.label("ROI не выбрана")
        layout.addWidget(self.roi_info)

        self.row(
            layout,
            self.button("Выбрать ROI", lambda: self.tool("roi")),
            self.button("Очистить", self.clear_roi)
        )

        layout.addWidget(
            self.button("Автоокно по ROI", self.auto_roi)
        )

        layout.addWidget(QLabel("Ручное окно GV"))

        self.gv_low = QDoubleSpinBox()
        self.gv_high = QDoubleSpinBox()

        for spin in (self.gv_low, self.gv_high):
            spin.setRange(-1000000000, 1000000000)
            spin.setDecimals(2)

        self.row(layout, self.gv_low, self.gv_high)

        layout.addWidget(
            self.button("Применить окно GV", self.manual_window)
        )

        layout.addWidget(QLabel("Масштаб объекта, мм/пиксель"))

        self.scale = QDoubleSpinBox()
        self.scale.setRange(0, 100)
        self.scale.setDecimals(8)
        self.scale.setSingleStep(0.001)

        self.scale.valueChanged.connect(
            self.scale_changed
        )

        layout.addWidget(self.scale)

        layout.addWidget(
            self.button(
                "Калибровать по последней линии",
                self.calibrate
            )
        )

        layout.addWidget(
            self.button(
                "Взять шаг детектора",
                self.use_detector_spacing
            )
        )

        layout.addWidget(self.label(
            "Шаг детектора не равен автоматически "
            "масштабу объекта. Учитывайте увеличение "
            "и плоскость расположения мерника."
        ))

        self.line_info = QPlainTextEdit()
        self.line_info.setReadOnly(True)
        self.line_info.setMinimumHeight(130)

        layout.addWidget(self.line_info)

        self.row(
            layout,
            self.button("Отменить", self.undo_line),
            self.button("Очистить линии", self.clear_lines)
        )

        layout.addStretch()

    def create_joint_tab(self):
        layout = self.scroll_tab("Стык")

        form = QFormLayout()

        fields = [
            ("joint", "№ стыка"),
            ("line", "№ линии"),
            ("drawing", "№ чертежа"),
            ("barcode", "Штрихкод"),
            ("diameter", "Диаметр, мм"),
            ("thickness", "Толщина, мм"),
            ("welder", "Клеймо"),
            ("material", "Материал"),
            ("category", "Категория"),
            ("report", "№ заключения"),
            ("date", "Дата контроля"),
            ("standard", "НД контроля"),
            ("acceptance", "НД оценки"),
            ("customer", "Заказчик"),
            ("contractor", "Подрядчик"),
            ("equipment", "Оборудование")
        ]

        for key, title in fields:
            edit = QLineEdit()
            edit.textChanged.connect(self.mark_dirty)

            self.card_fields[key] = edit

            form.addRow(title, edit)

        layout.addLayout(form)

        self.result_combo = QComboBox()
        self.result_combo.addItems([
            "Не определено",
            "Годен",
            "Ремонт",
            "Повторный контроль"
        ])

        self.result_combo.currentTextChanged.connect(
            self.mark_dirty
        )

        layout.addWidget(QLabel("Решение специалиста"))
        layout.addWidget(self.result_combo)

        layout.addWidget(QLabel(
            "Обнаруженные дефекты — столбец U"
        ))

        self.journal_u = QPlainTextEdit()
        self.journal_u.setMinimumHeight(115)

        self.journal_u.textChanged.connect(
            self.journal_changed
        )

        layout.addWidget(self.journal_u)

        self.journal_info = self.label()
        layout.addWidget(self.journal_info)

        self.row(
            layout,
            self.button("Копировать U", self.copy_u),
            self.button("ДНО", self.set_dno)
        )

        layout.addWidget(QLabel(
            "Примечание к текущей экспозиции"
        ))

        self.notes = QPlainTextEdit()
        self.notes.textChanged.connect(self.mark_dirty)

        layout.addWidget(self.notes)

        self.row(
            layout,
            self.button("Сохранить", self.save_record),
            self.button("PDF", self.export_pdf)
        )

        layout.addStretch()

    def create_rules_tab(self):
        layout = self.scroll_tab("Нормы")

        layout.addWidget(self.label(
            "Профиль объекта — объёмные дефекты\n"
            "По таблице, предоставленной пользователем.\n"
            "Обозначение и редакция НД требуют сверки."
        ))

        self.norm_group = QComboBox()
        self.norm_group.addItem("Выберите группу")
        self.norm_group.addItems(NORM_GROUPS)

        layout.addWidget(self.norm_group)

        self.norm_thickness = QDoubleSpinBox()
        self.norm_thickness.setRange(0, 1000)
        self.norm_thickness.setDecimals(3)
        self.norm_thickness.setSuffix(" мм")

        layout.addWidget(QLabel("Толщина стенки"))
        layout.addWidget(self.norm_thickness)

        self.row(
            layout,
            self.button("Из карточки", self.norm_from_card),
            self.button("Показать", self.show_norm)
        )

        self.norm_output = self.label()
        self.norm_output.setStyleSheet(
            "background:#171d24;"
            "padding:12px;"
            "color:#e2e8f0;"
            "font-size:14px;"
        )

        layout.addWidget(self.norm_output)

        self.norm_group.currentIndexChanged.connect(
            self.show_norm
        )

        self.norm_thickness.valueChanged.connect(
            self.show_norm
        )

        layout.addWidget(self.label(
            "Примечания по предоставленной таблице:\n\n"
            "• Включения длиной до 0,2 мм включительно "
            "не учитывают, если они не образуют "
            "скоплений и сетки дефектов.\n\n"
            "• Для швов короче 100 мм требуется "
            "пропорциональное уменьшение норм "
            "суммарной длины и количества.\n\n"
            "• Подрез: не более 10% толщины "
            "и не более 0,5 мм, суммарная "
            "протяжённость не более 30% длины шва. "
            "Имеются специальные запреты по PN, "
            "категории, группе среды и температуре.\n\n"
            "• Плоские дефекты, непровары и "
            "особые условия проверяются отдельно.\n\n"
            "Это справочник, а не автоматическое "
            "решение о допустимости."
        ))

        layout.addStretch()

    def create_annotation_tab(self):
        layout = self.scroll_tab("Разметка")

        layout.addWidget(self.label(
            "RedUsersLab Vision\n"
            "Подготовка данных для будущего ИИ"
        ))

        self.annotation_type = QComboBox()
        self.annotation_type.addItems(DEFECT_TYPES)

        layout.addWidget(self.annotation_type)

        self.annotation_count = QSpinBox()
        self.annotation_count.setRange(1, 10000)

        layout.addWidget(QLabel("Количество"))
        layout.addWidget(self.annotation_count)

        self.annotation_note = QLineEdit()
        self.annotation_note.setPlaceholderText(
            "Размеры / координаты / комментарий"
        )

        layout.addWidget(self.annotation_note)

        self.annotation_confirmed = QCheckBox(
            "Подтверждено специалистом"
        )

        layout.addWidget(self.annotation_confirmed)

        layout.addWidget(
            self.button(
                "Выделить область мышью",
                lambda: self.tool("annotation")
            )
        )

        self.annotation_list = QListWidget()
        layout.addWidget(self.annotation_list, 1)

        self.row(
            layout,
            self.button("Удалить", self.remove_annotation),
            self.button("Подтвердить", self.confirm_annotation)
        )

        layout.addWidget(
            self.button(
                "Экспорт разметки JSON",
                self.export_annotations
            )
        )

        layout.addWidget(self.label(
            "Координаты сохраняются в исходных пикселях "
            "конкретной экспозиции. "
            "Неподтверждённые области не считаются "
            "проверенными обучающими метками. "
            "Нейросеть ещё не подключена."
        ))

        layout.addStretch()

    def create_shortcuts(self):
        self.shortcuts = []

        actions = {
            "Ctrl+O": self.open_files,
            "Ctrl+S": self.save_record,
            "Ctrl+D": self.export_diagnostic,
            "Ctrl+P": self.export_pdf,
            "F2": lambda: self.apply_profile("Оригинал"),
            "F3": self.analyze,
            "F4": self.fit_view,
            "F5": lambda: self.apply_profile("Энергия"),
            "F6": lambda: self.apply_profile("MAX"),
            "F7": lambda: self.apply_profile("PRO"),
            "F8": lambda: self.apply_profile("MAX II"),
            "F9": lambda: self.apply_profile("Малый диаметр"),
            "F10": lambda: self.apply_profile("Большой диаметр"),
            "F11": self.fullscreen
        }

        for key, function in actions.items():
            shortcut = QShortcut(QKeySequence(key), self)

            shortcut.activated.connect(function)
            self.shortcuts.append(shortcut)

    def eventFilter(self, obj, event):
        if event.type() not in (
            QEvent.Type.KeyPress,
            QEvent.Type.KeyRelease
        ):
            return super().eventFilter(obj, event)

        if QApplication.activeWindow() is not self:
            return super().eventFilter(obj, event)

        focused = QApplication.focusWidget()

        if isinstance(
            focused,
            (
                QLineEdit,
                QPlainTextEdit,
                QAbstractSpinBox,
                QComboBox
            )
        ):
            return super().eventFilter(obj, event)

        key = event.key()

        if key == Qt.Key.Key_Space:
            if event.isAutoRepeat():
                return True

            self.space_held = (
                event.type() == QEvent.Type.KeyPress
            )

            self.refresh_image()
            return True

        if event.type() != QEvent.Type.KeyPress:
            return super().eventFilter(obj, event)

        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return super().eventFilter(obj, event)

        commands = {
            Qt.Key.Key_Left: lambda: self.step(-1),
            Qt.Key.Key_Right: lambda: self.step(1),
            Qt.Key.Key_PageUp: lambda: self.step(-1),
            Qt.Key.Key_PageDown: lambda: self.step(1),
            Qt.Key.Key_1: lambda: self.view.set_zoom(1.0),
            Qt.Key.Key_2: lambda: self.view.set_zoom(2.0),
            Qt.Key.Key_3: lambda: self.view.set_zoom(3.0),
            Qt.Key.Key_L: self.lens.toggle,
            Qt.Key.Key_R: lambda: self.tool("line"),
            Qt.Key.Key_A: lambda: self.tool("roi"),
            Qt.Key.Key_N: self.negative.toggle,
            Qt.Key.Key_Escape: lambda: self.tool("pan"),
            Qt.Key.Key_Tab: self.toggle_panels
        }

        if key in commands:
            commands[key]()
            return True

        return super().eventFilter(obj, event)

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def toggle_panels(self):
        visible = not self.left_panel.isVisible()
        self.left_panel.setVisible(visible)
        self.tabs.setVisible(visible)

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть снимки",
            "",
            "Радиография (*.dcm *.dicom *.diconde "
            "*.tif *.tiff *.png *.bmp *.jpg *.jpeg);;"
            "Все файлы (*.*)"
        )

        if paths:
            self.add_files(paths, True)

    def add_files(self, paths, select=False):
        first = None

        for path in paths:
            path = Path(path).resolve()

            if path.suffix.lower() not in FORMATS:
                continue

            key = os.path.normcase(str(path))

            if key not in self.known_files:
                item = QListWidgetItem(path.name)

                item.setData(
                    Qt.ItemDataRole.UserRole, str(path)
                )

                item.setToolTip(str(path))

                self.files.addItem(item)
                self.known_files[key] = item

            if first is None:
                first = self.known_files[key]

        if first is not None and (
            select or self.files.currentRow() < 0
        ):
            if self.files.currentItem() == first:
                self.select_file(first, None)
            else:
                self.files.setCurrentItem(first)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Выберите папку со снимками"
        )

        if not folder:
            return

        try:
            paths = sorted(
                (
                    path for path in Path(folder).iterdir()
                    if path.is_file()
                    and path.suffix.lower() in FORMATS
                ),
                key=lambda p: p.name.casefold()
            )

            self.add_files(paths, True)

        except Exception as exc:
            self.error(exc)

    def start_watch(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Папка автоматического импорта"
        )

        if not folder:
            return

        self.watch_dir = Path(folder)
        self.watch_states.clear()
        self.watch_failed.clear()
        self.watch_imported.clear()
        self.watch_pending.clear()

        self.watch_status.setText(
            f"Автоимпорт: {self.watch_dir.name}"
        )

        self.watch_status.setStyleSheet("color:#4ade80;")

        self.check_folder()

    def stop_watch(self):
        self.watch_dir = None
        self.watch_status.setText("Автоимпорт выключен")
        self.watch_status.setStyleSheet("")

    def check_folder(self):
        folder = self.watch_dir

        if folder is None:
            return

        try:
            paths = list(folder.iterdir())

            for path in paths:
                if (
                    not path.is_file()
                    or path.suffix.lower() not in FORMATS
                ):
                    continue

                try:
                    stamp = file_stamp(path)
                except OSError:
                    continue

                if stamp[0] == 0:
                    continue

                if self.watch_states.get(path) != stamp:
                    self.watch_states[path] = stamp
                    continue

                if (
                    self.watch_imported.get(path) == stamp
                    or self.watch_failed.get(path) == stamp
                    or path in self.watch_pending
                ):
                    continue

                if len(self.watch_pending) >= 3:
                    break

                self.watch_pending.add(path)

                def success(count, p=path, s=stamp, f=folder):
                    self.watch_pending.discard(p)

                    if self.watch_dir != f:
                        return

                    try:
                        if file_stamp(p) != s:
                            return
                    except OSError:
                        return

                    self.watch_imported[p] = s
                    self.add_files([p])

                    self.statusBar().showMessage(
                        f"Импорт: {p.name}, экспозиций: {count}"
                    )

                def failure(message, p=path, s=stamp, f=folder):
                    self.watch_pending.discard(p)

                    if self.watch_dir != f:
                        return

                    self.watch_failed[p] = s
                    self.add_files([p])

                    self.statusBar().showMessage(
                        f"Проверить {p.name}: {message}"
                    )

                self.submit(
                    check_import,
                    (path, stamp),
                    success,
                    failure,
                    background=True
                )

        except Exception as exc:
            self.statusBar().showMessage(
                f"Ошибка автоимпорта: {exc}"
            )

    def get_record_path(self, path, stamp):
        text = (
            os.path.normcase(str(Path(path).resolve()))
            + "|" + str(stamp[0])
            + "|" + str(stamp[1])
        )

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        return self.data_dir / (digest + ".json")

    def read_record(self):
        path = self.get_record_path(self.path, self.stamp)

        if path.exists():
            record = json.loads(
                path.read_text(encoding="utf-8-sig")
            )

            if not isinstance(record, dict):
                raise ValueError("Некорректная карточка стыка")

            if not isinstance(record.get("card", {}), dict):
                raise ValueError("Некорректные поля карточки")

            if len(record.get("frames", [])) != len(self.frames):
                raise ValueError(
                    "Количество экспозиций в сохранении "
                    "не совпадает с DCM. "
                    "Сохранение не перезаписано."
                )

            backup = path.with_suffix(".before_1_5.bak")

            if not backup.exists():
                shutil.copy2(path, backup)

            record.setdefault("card", {})

            for i, old in enumerate(record["frames"]):
                if not isinstance(old, dict):
                    raise ValueError("Некорректная запись кадра")

                merged = make_frame_record()
                merged.update(old)

                settings = dict(DEFAULT_SETTINGS)
                settings.update(old.get("settings", {}))

                if not 0 <= int(settings["mode"]) < len(MODES):
                    raise ValueError("Неизвестный профиль обработки")

                merged["settings"] = settings

                if not isinstance(merged["annotations"], list):
                    raise ValueError("Некорректная разметка")

                record["frames"][i] = merged

        else:
            record = {
                "card": {},
                "frames": [
                    make_frame_record()
                    for _ in self.frames
                ]
            }

        self.record = record
        self.record_path = path

    def current_record(self):
        if (
            self.record is None
            or self.index < 0
            or self.index >= len(self.record["frames"])
        ):
            return None

        return self.record["frames"][self.index]

    def capture_record(self):
        if self.record is None or self.loading_ui:
            return

        card = self.record["card"]

        for key, edit in self.card_fields.items():
            card[key] = edit.text()

        card["result"] = self.result_combo.currentText()
        card["journal_u"] = self.journal_u.toPlainText()

        fr = self.current_record()

        if fr is not None:
            fr["settings"] = dict(self.settings)
            fr["notes"] = self.notes.toPlainText()
            fr["reviewed"] = self.reviewed.isChecked()
            fr["recheck"] = self.recheck.isChecked()
            fr["scale"] = self.scale.value()

    def mark_dirty(self, *args):
        if self.loading_ui or self.record is None:
            return

        self.save_timer.start(600)

    def save_record(self):
        if self.record is None or self.record_path is None:
            return True

        self.save_timer.stop()
        self.capture_record()

        try:
            self.record["version"] = VERSION
            self.record["updated"] = now()

            write_json_atomic(self.record_path, self.record)

            self.statusBar().showMessage(
                "Карточка сохранена", 1800
            )

            return True

        except Exception as exc:
            self.error(
                f"Не удалось сохранить карточку:\n{exc}"
            )
            return False

    def select_file(self, item, previous=None):
        if item is None:
            return

        if not self.save_record():
            self.files.blockSignals(True)
            self.files.setCurrentItem(previous)
            self.files.blockSignals(False)
            return

        self.file_token += 1
        self.frame_token += 1
        self.render_token += 1

        token = self.file_token

        self.render_timer.stop()

        self.record = None
        self.record_path = None
        self.frames = []
        self.index = -1
        self.raw = None
        self.original = None
        self.processed = None
        self.previous_geometry = None

        self.view.clear()
        self.compare_view.clear()

        self.exposures.blockSignals(True)
        self.exposures.clear()
        self.exposures.blockSignals(False)

        self.thumb_queue.clear()
        self.strip.clear()

        self.path = Path(
            item.data(Qt.ItemDataRole.UserRole)
        )

        self.stamp = None
        self.diagnostic = []

        self.source_info.setText("")
        self.progress_label.setText("Просмотрено: —")
        self.title_label.setText(
            f"Индексирование: {self.path.name}"
        )

        self.loading_ui = True

        for edit in self.card_fields.values():
            edit.clear()

        self.notes.clear()
        self.journal_u.clear()
        self.result_combo.setCurrentIndex(0)
        self.annotation_list.clear()
        self.histogram.set_data(None)
        self.roi_info.setText("ROI не выбрана")
        self.line_info.clear()

        self.loading_ui = False

        path = self.path

        try:
            stamp = file_stamp(path)
            self.stamp = stamp
        except Exception as exc:
            self.error(exc)
            return

        details = self.diagnostic

        def worker():
            verify_source(path, stamp)
            frames = build_index(path, details)
            verify_source(path, stamp)
            return frames

        def success(frames):
            if token != self.file_token:
                return

            self.frames = frames

            try:
                self.read_record()
            except Exception as exc:
                self.record = None
                self.record_path = None
                self.error(exc)
                return

            self.loading_ui = True

            card = self.record["card"]

            for key, edit in self.card_fields.items():
                edit.setText(str(card.get(key, "")))

            self.journal_u.setPlainText(
                str(card.get("journal_u", ""))
            )

            self.result_combo.setCurrentText(
                str(card.get("result", "Не определено"))
            )

            self.loading_ui = False

            self.journal_changed()

            self.exposures.blockSignals(True)

            for i in range(len(frames)):
                self.exposures.addItem(
                    f"Экспозиция {i + 1}"
                )

            self.exposures.blockSignals(False)

            self.update_flags()
            self.build_strip()

            self.exposures.setCurrentRow(0)

        def failure(message):
            if token != self.file_token:
                return

            self.diagnostic.append(f"ОШИБКА: {message}")
            self.title_label.setText("Ошибка открытия снимка")
            self.error(message)

        self.submit(
            worker, (), success, failure
        )

    def select_frame(self, index):
        if (
            self.record is None
            or not 0 <= index < len(self.frames)
        ):
            return

        if self.index >= 0:
            self.capture_record()
            self.mark_dirty()

        self.frame_token += 1
        self.render_token += 1

        self.render_timer.stop()

        if self.load_future is not None:
            self.load_future.cancel()

        if self.render_future is not None:
            self.render_future.cancel()

        token = self.frame_token

        self.index = index

        frame = self.frames[index]
        fr = self.current_record()

        previous_geometry = self.previous_geometry
        geometry = (frame["width"], frame["height"])

        self.raw = None
        self.original = None
        self.processed = None

        self.view.clear()
        self.compare_view.clear()

        self.settings = dict(fr["settings"])

        self.loading_ui = True

        self.notes.setPlainText(fr["notes"])
        self.reviewed.setChecked(bool(fr["reviewed"]))
        self.recheck.setChecked(bool(fr["recheck"]))
        self.scale.setValue(float(fr["scale"]))

        self.sync_controls()

        self.loading_ui = False

        self.strip.blockSignals(True)
        self.strip.setCurrentRow(index)
        self.strip.blockSignals(False)

        self.title_label.setText(
            f"{self.path.name} — загрузка "
            f"{index + 1}/{len(self.frames)}"
        )

        self.source_info.setText("")
        self.histogram.set_data(None)
        self.roi_info.setText("Загрузка...")
        self.line_info.clear()

        self.update_annotations()

        path, stamp = self.path, self.stamp

        def success(bundle):
            if token != self.frame_token:
                return

            (
                self.raw,
                self.limits,
                self.original,
                self.stats
            ) = bundle

            self.processed = self.original

            self.view.set_image(self.original)
            self.compare_view.set_image(self.original)

            self.apply_orientation()

            self.previous_geometry = geometry

            if (
                previous_geometry != geometry
                or not self.keep_view.isChecked()
            ):
                self.view.fit()

            self.sync_compare()

            limits = fr["window"] or self.limits

            self.gv_low.setValue(float(limits[0]))
            self.gv_high.setValue(float(limits[1]))

            self.update_overlays()
            self.update_measurements()
            self.update_source_info()
            self.update_title()

            self.render()
            self.prefetch_neighbors()

        def failure(message):
            if token != self.frame_token:
                return

            self.title_label.setText(
                f"Ошибка чтения экспозиции {index + 1}"
            )

            self.error(message)

        self.load_future = self.submit(
            load_bundle,
            (path, stamp, index, frame),
            success,
            failure
        )

    def prefetch_neighbors(self):
        for i in (self.index + 1, self.index - 1):
            if 0 <= i < len(self.frames):
                self.submit(
                    CACHE.get,
                    (
                        self.path,
                        self.stamp,
                        i,
                        self.frames[i]
                    ),
                    lambda result: None,
                    lambda message: None,
                    background=True
                )

    def update_source_info(self):
        if self.raw is None:
            return

        frame = self.frames[self.index]
        minimum, maximum, mean = self.stats

        detector = frame.get("detector")

        spacing_text = (
            f"{detector[0]} × {detector[1]} мм"
            if detector else "нет данных"
        )

        self.source_info.setText(
            f"{frame['width']} × {frame['height']} px\n"
            f"{self.raw.dtype} / {frame['photo']}\n"
            f"GV min: {minimum:.0f}\n"
            f"GV max: {maximum:.0f}\n"
            f"GV mean: {mean:.3f}\n"
            f"Шаг детектора:\n{spacing_text}"
        )

    def update_title(self):
        if self.raw is None:
            return

        fr = self.current_record()

        suffix = ""

        if fr and fr["window"]:
            suffix += " · окно GV"

        if self.compare_view.isVisible():
            suffix += " · справа: оригинал"

        if self.space_held:
            suffix += " · просмотр оригинала"

        self.title_label.setText(
            f"{self.path.name}  |  "
            f"{self.index + 1}/{len(self.frames)}  |  "
            f"{MODES[self.settings['mode']]}{suffix}"
        )

    def step(self, delta):
        if not self.frames:
            return

        target = min(
            len(self.frames) - 1,
            max(0, self.index + delta)
        )

        self.exposures.setCurrentRow(target)

    def next_unreviewed(self):
        if self.record is None:
            return

        self.capture_record()

        count = len(self.frames)

        for offset in range(1, count + 1):
            i = (self.index + offset) % count
            fr = self.record["frames"][i]

            if not fr["reviewed"] or fr["recheck"]:
                self.exposures.setCurrentRow(i)
                return

        self.info_message(
            "Все экспозиции отмечены просмотренными."
        )

    def flags_changed(self):
        if self.loading_ui or self.current_record() is None:
            return

        self.capture_record()
        self.update_flags()
        self.mark_dirty()

    def update_flags(self):
        if self.record is None:
            return

        done = 0
        repeat = 0

        for i, fr in enumerate(self.record["frames"]):
            item = self.exposures.item(i)

            if item is None:
                continue

            if fr["recheck"]:
                status = "ПОВТОР"
                color = "#fbbf24"
                repeat += 1

            elif fr["reviewed"]:
                status = "✓"
                color = "#4ade80"
                done += 1

            else:
                status = ""
                color = "#cbd5e1"

            item.setText(
                f"{i + 1:03d}  Экспозиция  {status}"
            )

            item.setForeground(QColor(color))

        self.progress_label.setText(
            f"Просмотрено: {done} / {len(self.frames)}\n"
            f"На проверке: {repeat}"
        )

    def sync_controls(self):
        old = self.loading_ui
        self.loading_ui = True

        self.mode.setCurrentIndex(
            int(self.settings["mode"])
        )

        self.negative.setChecked(
            bool(self.settings["negative"])
        )

        for key, (slider, spin) in self.controls.items():
            spin.setValue(int(self.settings[key]))

        self.loading_ui = old

    def mode_changed(self, index):
        if self.loading_ui:
            return

        self.settings["mode"] = index
        self.queue_render()

    def negative_changed(self, value):
        if self.loading_ui:
            return

        self.settings["negative"] = value
        self.queue_render()

    def control_changed(self, key, value):
        if self.loading_ui:
            return

        self.settings[key] = value
        self.queue_render()

    def apply_profile(self, name):
        if name not in PROFILES:
            return

        values = PROFILES[name]

        keys = (
            "mode", "gamma", "shift", "width",
            "sharp", "noise", "local"
        )

        for key, value in zip(keys, values):
            self.settings[key] = value

        for key in (
            "fine", "medium", "halo", "background"
        ):
            self.settings[key] = DEFAULT_SETTINGS[key]

        self.settings["negative"] = False

        if name == "Малый диаметр":
            self.settings["flip_v"] = True

        fr = self.current_record()

        if fr is not None:
            fr["window"] = None

        self.sync_controls()
        self.apply_orientation()
        self.queue_render()

    def queue_render(self):
        self.render_token += 1

        if self.render_future is not None:
            self.render_future.cancel()

        self.capture_record()
        self.mark_dirty()

        if self.raw is not None:
            self.render_timer.start(100)

            self.statusBar().showMessage(
                "Обработка изображения..."
            )

    def render(self):
        if self.raw is None:
            return

        self.render_token += 1

        token = self.render_token
        frame_token = self.frame_token

        fr = self.current_record()
        settings = dict(self.settings)

        window = (
            list(fr["window"])
            if fr and fr["window"]
            else None
        )

        photo = self.frames[self.index]["photo"]

        def success(image):
            if (
                token != self.render_token
                or frame_token != self.frame_token
            ):
                return

            self.processed = image
            self.refresh_image()
            self.update_title()

            self.statusBar().showMessage(
                f"Готово · {MODES[settings['mode']]}",
                2000
            )

        def failure(message):
            if token == self.render_token:
                self.error(message)

        self.render_future = self.submit(
            process_image,
            (
                self.raw,
                photo,
                self.limits,
                settings,
                window
            ),
            success,
            failure
        )

    def refresh_image(self):
        if self.raw is None:
            return

        image = (
            self.original if self.space_held
            else self.processed
        )

        if image is not None:
            self.view.set_image(image)

        self.update_title()

    def apply_all(self):
        if self.record is None:
            return

        answer = QMessageBox.question(
            self,
            APP_NAME,
            "Применить текущую обработку и ориентацию "
            "ко всем экспозициям?\n"
            "Пользовательские окна GV будут сброшены.\n"
            "Измерения, разметка и заметки сохранятся."
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        for fr in self.record["frames"]:
            fr["settings"] = dict(self.settings)
            fr["window"] = None

        self.save_record()
        self.build_strip()
        self.queue_render()

    def save_profile(self):
        try:
            path = self.data_dir.parent / "user_profile_1_5.json"

            write_json_atomic(path, self.settings)

            self.info_message("Профиль сохранён.")

        except Exception as exc:
            self.error(exc)

    def load_profile(self):
        try:
            path = self.data_dir.parent / "user_profile_1_5.json"

            if not path.exists():
                path = (
                    self.data_dir.parent
                    / "user_profile_1_4.json"
                )

            if not path.exists():
                self.info_message("Профиль ещё не сохранён.")
                return

            data = json.loads(
                path.read_text(encoding="utf-8-sig")
            )

            settings = dict(DEFAULT_SETTINGS)

            for key in settings:
                if key in data:
                    settings[key] = data[key]

            if not 0 <= int(settings["mode"]) < len(MODES):
                raise ValueError("Неизвестный режим профиля")

            self.settings = settings

            fr = self.current_record()

            if fr is not None:
                fr["window"] = None

            self.sync_controls()
            self.apply_orientation()
            self.queue_render()

        except Exception as exc:
            self.error(exc)

    def apply_orientation(self):
        self.view.orientation(self.settings)
        self.compare_view.orientation(self.settings)

        self.sync_compare()

    def flip(self, key):
        self.settings[key] = not self.settings[key]

        self.apply_orientation()
        self.mark_dirty()
        self.refresh_thumbnail()

    def rotate(self, delta):
        self.settings["rotation"] = (
            self.settings["rotation"] + delta
        ) % 360

        self.apply_orientation()
        self.view.fit()
        self.mark_dirty()
        self.refresh_thumbnail()

    def reset_orientation(self):
        self.settings["flip_v"] = False
        self.settings["flip_h"] = False
        self.settings["rotation"] = 0

        self.apply_orientation()
        self.fit_view()
        self.mark_dirty()
        self.refresh_thumbnail()

    def fit_view(self):
        self.view.fit()
        self.sync_compare()

    def sync_compare(self):
        if self.compare_view.isVisible():
            self.compare_view.zoom = self.view.zoom
            self.compare_view.center_x = self.view.center_x
            self.compare_view.center_y = self.view.center_y
            self.compare_view.fitted = False
            self.compare_view.update()

    def sync_main(self):
        if self.compare_view.isVisible():
            self.view.zoom = self.compare_view.zoom
            self.view.center_x = self.compare_view.center_x
            self.view.center_y = self.compare_view.center_y
            self.view.fitted = False
            self.view.update()

    def toggle_compare(self):
        visible = not self.compare_view.isVisible()

        self.compare_view.setVisible(visible)

        if visible:
            self.compare_splitter.setSizes([500, 500])

        QTimer.singleShot(30, self.fit_view)
        self.update_title()

    def update_lens(self, *args):
        self.view.lens = self.lens.isChecked()
        self.view.lens_factor = int(
            self.lens_factor.currentText()
        )

        for view in (self.view, self.compare_view):
            view.smooth = self.smooth.isChecked()
            view.update()

    def show_cursor(self, x, y):
        if self.raw is None:
            return

        if 0 <= y < self.raw.shape[0] and 0 <= x < self.raw.shape[1]:
            gv = float(self.raw[y, x])

            self.cursor_label.setText(
                f"X: {x} px    Y: {y} px    "
                f"GV: {gv:.2f}    "
                f"Масштаб: {self.view.zoom * 100:.1f}%"
            )

    def tool(self, name):
        self.view.set_tool(name)

        names = {
            "pan": "Перемещение",
            "line": "Линейка: выберите две точки",
            "roi": "Выделите область ROI",
            "annotation": "Выделите область разметки"
        }

        self.statusBar().showMessage(names.get(name, ""))

        if name == "annotation":
            self.tabs.setCurrentIndex(4)

    def on_selection(self, kind, data):
        fr = self.current_record()

        if fr is None or self.raw is None:
            return

        if kind == "line":
            if math.hypot(
                data[2] - data[0],
                data[3] - data[1]
            ) > 0:
                fr["lines"].append(data)

            self.tabs.setCurrentIndex(1)

        elif kind == "roi":
            fr["roi"] = data
            self.tabs.setCurrentIndex(1)

        elif kind == "annotation":
            fr["annotations"].append({
                "bbox": data,
                "type": self.annotation_type.currentText(),
                "count": self.annotation_count.value(),
                "note": self.annotation_note.text(),
                "confirmed": self.annotation_confirmed.isChecked(),
                "created": now()
            })

            self.annotation_confirmed.setChecked(False)

        self.update_overlays()
        self.update_measurements()
        self.update_annotations()
        self.mark_dirty()

    def update_overlays(self):
        fr = self.current_record()

        if fr is None:
            return

        self.view.lines = fr["lines"]
        self.view.roi = fr["roi"]
        self.view.annotations = fr["annotations"]

        self.view.update()

    def roi_array(self):
        fr = self.current_record()

        if fr is None or self.raw is None or not fr["roi"]:
            return None

        x0, y0, x1, y1 = map(int, fr["roi"])

        if not (
            0 <= x0 < x1 <= self.raw.shape[1]
            and 0 <= y0 < y1 <= self.raw.shape[0]
        ):
            return None

        return self.raw[y0:y1, x0:x1]

    def update_measurements(self):
        if self.raw is None:
            return

        fr = self.current_record()
        area = self.roi_array()

        if area is None:
            self.roi_info.setText("ROI не выбрана")

            self.histogram.set_data(self.raw)
            self.hist_label.setText(
                "Гистограмма: весь кадр, логарифмическая"
            )

        else:
            height, width = area.shape

            text = (
                f"ROI: {width} × {height} px\n"
                f"Пикселей: {area.size}\n"
                f"GV MIN: {float(area.min()):.3f}\n"
                f"GV MAX: {float(area.max()):.3f}\n"
                f"GV MEAN: "
                f"{area.mean(dtype=np.float64):.3f}\n"
                f"GV STD: "
                f"{area.std(dtype=np.float64):.3f}"
            )

            scale = self.scale.value()

            if scale > 0:
                text += (
                    f"\nРазмер: {width * scale:.3f} × "
                    f"{height * scale:.3f} мм"
                    f"\nПлощадь ROI: "
                    f"{area.size * scale * scale:.3f} мм²"
                )

            self.roi_info.setText(text)
            self.histogram.set_data(area)
            self.hist_label.setText(
                "Гистограмма: ROI, логарифмическая"
            )

        lines = []

        for i, line in enumerate(fr["lines"]):
            x1, y1, x2, y2 = line

            distance = math.hypot(x2 - x1, y2 - y1)
            angle = math.degrees(
                math.atan2(y2 - y1, x2 - x1)
            )

            text = (
                f"{i + 1}. {distance:.3f} px"
            )

            if self.scale.value() > 0:
                text += (
                    f" = {distance * self.scale.value():.3f} мм"
                )

            text += f"\n   Угол в исходных осях: {angle:.2f}°"

            lines.append(text)

        self.line_info.setPlainText(
            "\n".join(lines) if lines else "Нет измерений"
        )

    def scale_changed(self, value):
        if self.loading_ui:
            return

        fr = self.current_record()

        if fr is not None:
            fr["scale"] = value

        self.update_measurements()
        self.mark_dirty()

    def calibrate(self):
        fr = self.current_record()

        if fr is None or not fr["lines"]:
            self.info_message(
                "Сначала проведите линию между известными "
                "отметками мерника."
            )
            return

        x1, y1, x2, y2 = fr["lines"][-1]

        distance = math.hypot(x2 - x1, y2 - y1)

        if distance <= 0:
            return

        length, ok = QInputDialog.getDouble(
            self,
            "Калибровка",
            "Фактическое расстояние между отметками, мм:",
            10.0, 0.000001, 100000.0, 6
        )

        if not ok:
            return

        scale = length / distance

        if not 0 < scale <= self.scale.maximum():
            self.error("Получен недопустимый масштаб.")
            return

        self.scale.setValue(scale)

        self.info_message(
            f"Масштаб: {scale:.8f} мм/пиксель.\n"
            "Проверьте плоскость мерника и геометрию объекта."
        )

    def use_detector_spacing(self):
        if self.raw is None:
            return

        spacing = self.frames[self.index].get("detector")

        if not spacing:
            self.info_message(
                "Шаг детектора не найден в метаданных."
            )
            return

        if not math.isclose(
            spacing[0], spacing[1], rel_tol=1e-6
        ):
            self.error(
                "Шаг по осям отличается. "
                "Скалярная калибровка неприменима."
            )
            return

        answer = QMessageBox.question(
            self,
            APP_NAME,
            "Использовать масштаб в плоскости детектора?\n"
            "Геометрическое увеличение не учитывается."
        )

        if answer == QMessageBox.StandardButton.Yes:
            self.scale.setValue(spacing[0])

    def auto_roi(self):
        area = self.roi_array()

        if area is None or area.size < 16:
            self.info_message("Выделите ROI не менее 16 пикселей.")
            return

        low, high = np.percentile(area, [0.5, 99.5])

        if high <= low:
            self.error("Недостаточный диапазон GV в ROI.")
            return

        self.gv_low.setValue(float(low))
        self.gv_high.setValue(float(high))

        self.manual_window()

    def manual_window(self):
        fr = self.current_record()

        if fr is None or self.raw is None:
            return

        low = self.gv_low.value()
        high = self.gv_high.value()

        if high <= low:
            self.error("Верхняя граница должна быть больше нижней.")
            return

        self.apply_profile("Оригинал")
        fr["window"] = [low, high]
        self.queue_render()

    def clear_roi(self):
        fr = self.current_record()

        if fr is None:
            return

        fr["roi"] = None
        fr["window"] = None

        self.update_overlays()
        self.update_measurements()

        if self.limits is not None:
            self.gv_low.setValue(self.limits[0])
            self.gv_high.setValue(self.limits[1])

        self.queue_render()

    def undo_line(self):
        fr = self.current_record()

        if fr and fr["lines"]:
            fr["lines"].pop()
            self.update_overlays()
            self.update_measurements()
            self.mark_dirty()

    def clear_lines(self):
        fr = self.current_record()

        if fr is not None:
            fr["lines"].clear()
            self.update_overlays()
            self.update_measurements()
            self.mark_dirty()

    def journal_changed(self):
        text = self.journal_u.toPlainText()

        acceptable = text.count("<")
        unacceptable = text.count(">")

        if text.strip().upper() == "ДНО":
            message = "Запись: дефектов не обнаружено"

        elif text.strip():
            intervals = len(
                re.findall(r"\(\s*\d+\s*-\s*\d+\s*\)", text)
            )

            message = (
                f"Интервалов: {intervals}\n"
                f"Знаков допустимости <: {acceptable}\n"
                f"Знаков недопустимости >: {unacceptable}"
            )

            if unacceptable:
                message += "\nЕсть отметка о недопустимости."

        else:
            message = "Описание не заполнено"

        self.journal_info.setText(message)

        self.journal_info.setStyleSheet(
            "color:#f87171;"
            if unacceptable else "color:#cbd5e1;"
        )

        self.mark_dirty()

    def copy_u(self):
        QApplication.clipboard().setText(
            self.journal_u.toPlainText()
        )

        self.statusBar().showMessage(
            "Строка U скопирована", 2000
        )

    def set_dno(self):
        if self.journal_u.toPlainText().strip():
            answer = QMessageBox.question(
                self,
                APP_NAME,
                "Заменить имеющееся описание на ДНО?"
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        self.journal_u.setPlainText("ДНО")

    def norm_from_card(self):
        value = self.card_fields[
            "thickness"
        ].text().strip().replace(",", ".")

        try:
            thickness = float(value)

            if not 0 < thickness <= 1000:
                raise ValueError()

            self.norm_thickness.setValue(thickness)

        except ValueError:
            self.info_message(
                "Заполните толщину стенки в карточке."
            )
            return

        category = self.card_fields[
            "category"
        ].text().upper().replace(" ", "")

        category = (
            category.replace("А", "A")
            .replace("В", "V")
            .replace("B", "V")
        )

        groups = {
            "IA": 1, "IБ": 1, "IV": 1,
            "IIA": 1, "IIБ": 1, "IIV": 1,
            "IIIБ": 1,
            "IIIV": 2,
            "IVБ": 3, "IVV": 3, "VV": 3
        }

        if category in groups and category != "IV":
            self.norm_group.setCurrentIndex(groups[category])
        else:
            self.norm_group.setCurrentIndex(0)

        self.show_norm()

    def show_norm(self, *args):
        group = self.norm_group.currentIndex() - 1
        thickness = self.norm_thickness.value()

        if group < 0 or thickness <= 0:
            self.norm_output.setText(
                "Укажите группу и толщину стенки."
            )
            return

        row = next(
            row for row in NORM_TABLE[group]
            if thickness <= row[0]
        )

        _, width, length, cluster, total = row

        self.norm_output.setText(
            f"Группа: {NORM_GROUPS[group]}\n"
            f"Толщина: {thickness:g} мм\n\n"
            f"Ширина / диаметр:\n"
            f"{width:g} мм\n\n"
            f"Длина включения:\n"
            f"{length:g} мм\n\n"
            f"Длина скопления:\n"
            f"{cluster:g} мм\n\n"
            f"Суммарная длина на любом "
            f"участке 100 мм:\n"
            f"{total:g} мм\n\n"
            "Справочное отображение. "
            "Требуется проверка применимости НД."
        )

    def update_annotations(self):
        self.annotation_list.clear()
        fr = self.current_record()

        if fr is None:
            return

        for i, annotation in enumerate(fr["annotations"]):
            status = (
                "✓" if annotation.get("confirmed") else "?"
            )

            label = annotation.get("type", "Неизвестно")

            item = QListWidgetItem(
                f"{i + 1}. {status} {label}"
            )

            item.setToolTip(
                str(annotation.get("note", ""))
            )

            item.setForeground(QColor(
                "#4ade80"
                if annotation.get("confirmed")
                else "#fbbf24"
            ))

            self.annotation_list.addItem(item)

    def remove_annotation(self):
        fr = self.current_record()
        index = self.annotation_list.currentRow()

        if fr is None or index < 0:
            return

        if index < len(fr["annotations"]):
            del fr["annotations"][index]

            self.update_annotations()
            self.update_overlays()
            self.mark_dirty()

    def confirm_annotation(self):
        fr = self.current_record()
        index = self.annotation_list.currentRow()

        if fr is None or index < 0:
            return

        if index < len(fr["annotations"]):
            annotation = fr["annotations"][index]

            annotation["confirmed"] = True
            annotation["confirmed_at"] = now()

            self.update_annotations()
            self.update_overlays()
            self.mark_dirty()

    def safe_output(self, target):
        target = Path(target).resolve()

        if self.path is not None:
            if target == self.path.resolve():
                raise ValueError(
                    "Нельзя перезаписать исходный снимок."
                )

        if target.suffix.lower() in FORMATS:
            raise ValueError(
                "Выберите расширение выходного документа."
            )

        return target

    def export_annotations(self):
        if self.record is None:
            return

        if not self.save_record():
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт разметки",
            str(
                Path.home()
                / f"{self.path.stem}_annotations.json"
            ),
            "JSON (*.json)"
        )

        if not target:
            return

        try:
            target = self.safe_output(target)

            if target.suffix.lower() != ".json":
                raise ValueError("Требуется файл .json")

            verify_source(self.path, self.stamp)

            data = {
                "application": APP_NAME,
                "version": VERSION,
                "created": now(),
                "source_name": self.path.name,
                "source_size": self.stamp[0],
                "source_mtime_ns": self.stamp[1],
                "coordinate_system": (
                    "Original image pixels; "
                    "bbox=[x0,y0,x1,y1]; "
                    "x1,y1 exclusive"
                ),
                "card": self.record["card"],
                "frames": []
            }

            for i, fr in enumerate(self.record["frames"]):
                frame = self.frames[i]

                data["frames"].append({
                    "exposure": i + 1,
                    "width": frame["width"],
                    "height": frame["height"],
                    "pixel_data_offset": frame.get("offset"),
                    "reviewed": fr["reviewed"],
                    "recheck": fr["recheck"],
                    "notes": fr["notes"],
                    "scale_mm_per_pixel": fr["scale"],
                    "annotations": fr["annotations"]
                })

            write_json_atomic(target, data)

            self.info_message(
                "Разметка сохранена.\n"
                "Исходные изображения в JSON не включены."
            )

        except Exception as exc:
            self.error(exc)

    def analyze(self):
        if self.raw is None:
            return

        if self.view.boxes:
            self.view.boxes = []
            self.view.update()
            return

        token = self.frame_token

        self.statusBar().showMessage(
            "Поиск локальных перепадов яркости..."
        )

        def success(boxes):
            if token != self.frame_token:
                return

            self.view.boxes = boxes
            self.view.update()

            self.statusBar().showMessage(
                f"Найдено областей контраста: {len(boxes)}. "
                "Не является классификацией дефектов."
            )

        self.submit(
            analyze_raw,
            (self.raw, self.sensitivity.value()),
            success
        )

    def toggle_strip(self):
        self.strip.setVisible(not self.strip.isVisible())

        if self.strip.isVisible():
            self.build_strip()

    def build_strip(self):
        self.strip.blockSignals(True)
        self.strip.clear()
        self.thumb_queue.clear()

        for i in range(len(self.frames)):
            self.strip.addItem(
                QListWidgetItem(f"№ {i + 1}")
            )

        self.strip.setCurrentRow(self.index)
        self.strip.blockSignals(False)

        if self.strip.isVisible():
            current = max(0, self.index)

            self.thumb_queue = sorted(
                range(len(self.frames)),
                key=lambda i: abs(i - current)
            )

    def refresh_thumbnail(self):
        if self.index >= 0 and self.strip.isVisible():
            self.capture_record()
            self.thumb_queue.insert(0, self.index)

    def next_thumbnail(self):
        if (
            self.thumb_busy
            or not self.strip.isVisible()
            or not self.thumb_queue
            or self.record is None
        ):
            return

        index = self.thumb_queue.pop(0)

        if not 0 <= index < len(self.frames):
            return

        token = self.file_token

        self.thumb_busy = True

        settings = dict(
            self.record["frames"][index]["settings"]
        )

        def success(image):
            self.thumb_busy = False

            if token != self.file_token:
                return

            item = self.strip.item(index)

            if item is not None:
                item.setIcon(
                    QIcon(QPixmap.fromImage(qimage_gray(image)))
                )

        def failure(message):
            self.thumb_busy = False

            if token == self.file_token:
                item = self.strip.item(index)

                if item is not None:
                    item.setToolTip(message)

        self.submit(
            get_thumbnail,
            (
                self.path,
                self.stamp,
                index,
                self.frames[index],
                settings
            ),
            success,
            failure,
            background=True
        )

    def strip_selected(self, index):
        if 0 <= index < len(self.frames):
            self.exposures.setCurrentRow(index)

    def export_diagnostic(self):
        if self.path is None or self.stamp is None:
            self.info_message("Сначала откройте файл.")
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить диагностику",
            str(
                Path.home()
                / "RedUsersLab_Diagnostic_1_5.txt"
            ),
            "Текст (*.txt)"
        )

        if not target:
            return

        try:
            target = self.safe_output(target)

            if target.suffix.lower() != ".txt":
                raise ValueError("Требуется файл .txt")

        except Exception as exc:
            self.error(exc)
            return

        self.statusBar().showMessage(
            "Диагностика всех экспозиций выполняется в фоне..."
        )

        def success(text):
            try:
                target.write_text(
                    text, encoding="utf-8-sig"
                )

                self.info_message(
                    f"Диагностика сохранена:\n{target}"
                )

            except Exception as exc:
                self.error(exc)

        self.submit(
            source_diagnostic,
            (
                self.path,
                self.stamp,
                list(self.frames),
                list(self.diagnostic),
                self.index,
                self.raw
            ),
            success,
            self.error,
            background=True
        )

    def export_pdf(self):
        if self.record is None:
            return

        if not self.save_record():
            return

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить проект отчёта",
            str(
                Path.home()
                / f"{self.path.stem}_RedUsersLab.pdf"
            ),
            "PDF (*.pdf)"
        )

        if not target:
            return

        try:
            target = self.safe_output(target)

            if target.suffix.lower() != ".pdf":
                raise ValueError("Требуется файл .pdf")

            card = self.record["card"]

            def esc(value):
                return html.escape(str(value)).replace(
                    "\n", "<br>"
                )

            lines = [
                "<html><body "
                "style='font-family:Arial;font-size:10pt;'>",
                f"<h1>{APP_NAME}</h1>",
                f"<p>{SUBTITLE} / {VERSION}</p>",
                "<h2>ПРОЕКТ ОТЧЁТА РК</h2>",
                "<p><b>Не является утверждённым "
                "заключением.</b></p>",
                f"<p>Дата формирования: {esc(now())}<br>",
                f"Файл: {esc(self.path.name)}<br>",
                f"Экспозиций: {len(self.frames)}</p>"
            ]

            titles = {
                "joint": "№ стыка",
                "line": "№ линии",
                "drawing": "№ чертежа",
                "barcode": "Штрихкод",
                "diameter": "Диаметр",
                "thickness": "Толщина",
                "welder": "Клеймо",
                "material": "Материал",
                "category": "Категория",
                "report": "№ заключения",
                "date": "Дата контроля",
                "standard": "НД контроля",
                "acceptance": "НД оценки",
                "customer": "Заказчик",
                "contractor": "Подрядчик",
                "equipment": "Оборудование",
                "result": "Решение специалиста"
            }

            for key, title in titles.items():
                value = card.get(key, "")

                if value:
                    lines.append(
                        f"<b>{title}:</b> {esc(value)}<br>"
                    )

            lines.append(
                "<h3>Описание дефектов из журнала</h3>"
            )

            lines.append(
                f"<p>{esc(card.get('journal_u', ''))}</p>"
            )

            lines.append(
                "<table border='1' cellspacing='0' "
                "cellpadding='4' width='100%'>"
                "<tr><th>№</th><th>Статус</th>"
                "<th>Измерения</th><th>Примечание</th>"
                "<th>Разметок</th></tr>"
            )

            for i, fr in enumerate(self.record["frames"]):
                status = (
                    "Повторная проверка"
                    if fr["recheck"]
                    else (
                        "Просмотрено"
                        if fr["reviewed"]
                        else "Не просмотрено"
                    )
                )

                measures = []

                for x1, y1, x2, y2 in fr["lines"]:
                    pixels = math.hypot(x2 - x1, y2 - y1)
                    text = f"{pixels:.3f} px"

                    if fr["scale"] > 0:
                        text += (
                            f" / {pixels * fr['scale']:.3f} мм"
                        )

                    measures.append(text)

                lines.append(
                    "<tr>"
                    f"<td>{i + 1}</td>"
                    f"<td>{status}</td>"
                    f"<td>{'<br>'.join(measures)}</td>"
                    f"<td>{esc(fr['notes'])}</td>"
                    f"<td>{len(fr['annotations'])}</td>"
                    "</tr>"
                )

            lines.append("</table>")

            lines.append(
                "<p>Калибровка, применимость нормативов "
                "и результаты подлежат проверке специалистом.</p>"
            )

            lines.append(
                "<p>Контроль произвёл: ____________________</p>"
                "<p>Проверил: ____________________________</p>"
                "</body></html>"
            )

            document = QTextDocument()
            document.setHtml("".join(lines))

            writer = QPdfWriter(str(target))
            writer.setResolution(96)

            document.print_(writer)

            del writer

            if not target.exists() or target.stat().st_size == 0:
                raise ValueError("PDF не создан")

            self.info_message(f"Проект сохранён:\n{target}")

        except Exception as exc:
            self.error(exc)

    def closeEvent(self, event):
        if not self.save_record():
            event.ignore()
            return

        self.poll_timer.stop()
        self.render_timer.stop()
        self.watch_timer.stop()
        self.thumb_timer.stop()

        self.pool.shutdown(
            wait=False, cancel_futures=True
        )

        self.background_pool.shutdown(
            wait=False, cancel_futures=True
        )

        event.accept()


STYLE = """
QWidget {
    background-color: #12161c;
    color: #dce3ec;
    font-family: Segoe UI;
    font-size: 12px;
}

QMainWindow {
    background-color: #101318;
}

QLabel {
    background: transparent;
    padding: 2px;
}

QPushButton {
    background-color: #252d38;
    border: 1px solid #394453;
    border-radius: 5px;
    padding: 6px 8px;
    min-height: 17px;
}

QPushButton:hover {
    background-color: #394453;
    border: 1px solid #ef4444;
}

QPushButton:pressed {
    background-color: #991b1b;
}

QPushButton:disabled {
    color: #64748b;
    background-color: #171c23;
}

QLineEdit, QPlainTextEdit, QSpinBox,
QDoubleSpinBox, QComboBox {
    background-color: #0d1117;
    border: 1px solid #354050;
    border-radius: 4px;
    padding: 5px;
    selection-background-color: #9f2424;
}

QLineEdit:focus, QPlainTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #ef4444;
}

QListWidget {
    background-color: #0d1117;
    border: 1px solid #2b3543;
    border-radius: 5px;
    outline: none;
}

QListWidget::item {
    padding: 5px;
    border-radius: 3px;
}

QListWidget::item:selected {
    background-color: #722626;
    color: #ffffff;
}

QListWidget::item:hover {
    background-color: #303a47;
}

QTabWidget::pane {
    border: 1px solid #303a47;
}

QTabBar::tab {
    background: #202732;
    padding: 7px;
    color: #aab5c4;
    border-bottom: 2px solid #202732;
}

QTabBar::tab:selected {
    background: #2b3441;
    color: #ffffff;
    border-bottom: 2px solid #ef4444;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #374151;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #d63a3a;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #ecedef;
    width: 13px;
    margin: -4px 0;
    border-radius: 6px;
}

QCheckBox {
    spacing: 6px;
    padding: 3px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #607086;
    border-radius: 3px;
    background: #10151b;
}

QCheckBox::indicator:checked {
    background: #dc3939;
    border: 1px solid #ef4444;
}

QScrollArea {
    border: none;
}

QScrollBar:vertical {
    background: #11161c;
    width: 12px;
}

QScrollBar::handle:vertical {
    background: #465466;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar:horizontal {
    background: #11161c;
    height: 12px;
}

QScrollBar::handle:horizontal {
    background: #465466;
    border-radius: 5px;
}

QSplitter::handle {
    background-color: #303945;
}

QStatusBar {
    background: #171d25;
    color: #a8b6c7;
}

QToolTip {
    background: #242e3a;
    color: #ffffff;
    border: 1px solid #485568;
    padding: 4px;
}
"""


def exception_hook(exc_type, exc_value, exc_traceback):
    message = "".join(
        traceback.format_exception(
            exc_type, exc_value, exc_traceback
        )
    )

    try:
        path = Path(
            QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.AppLocalDataLocation
            )
        )

        path.mkdir(parents=True, exist_ok=True)

        error_file = path / "RedUsersLab_Error.txt"

        with open(
            error_file, "a", encoding="utf-8"
        ) as stream:
            stream.write(
                f"\n\n{now()}\n{message}"
            )

        QMessageBox.critical(
            None,
            APP_NAME,
            f"Ошибка программы:\n{exc_value}\n\n"
            f"Журнал:\n{error_file}"
        )

    except Exception:
        sys.__excepthook__(
            exc_type, exc_value, exc_traceback
        )


def main():
    app = QApplication(sys.argv)

    # Сохранены внутренние идентификаторы версии 1.4,
    # чтобы не потерять существующие записи.
    app.setApplicationName("DefectVision")
    app.setOrganizationName("DefectVisionNDT")

    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(VERSION)

    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    sys.excepthook = exception_hook

    window = RedUsersLab()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
