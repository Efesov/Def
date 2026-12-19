import sys
import os
import math
import mmap
import struct
import json
import html
import hashlib
import traceback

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
)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QPushButton,
    QLabel,
    QListWidget,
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
    QListWidgetItem,
)


APP_NAME = "DefectVision NDT PRO 1.3"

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

DEFAULT_SETTINGS = {
    "gamma": 128,
    "shift": 1900,
    "width": 4500,
    "sharp": 0,
    "noise": 0,
    "local": 0,
    "mode": 0,
    "negative": False,
    "flip_v": False,
    "flip_h": False,
    "rotation": 0,
}

MODES = [
    "Оригинал / окно",
    "Выравнивание MIN",
    "Выравнивание MED",
    "Выравнивание MAX",
    "Высокая энергия",
    "Выравнивание PRO",
]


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

    group, number = struct.unpack_from(
        "<HH", data, pos
    )

    if group == 0xFFFE:
        length = struct.unpack_from(
            "<I", data, pos + 4
        )[0]

        return {
            "tag": (group, number),
            "vr": "ITEM",
            "pos": pos,
            "start": pos + 8,
            "length": length,
            "end": pos + 8 + length,
            "undefined": length == 0xFFFFFFFF,
        }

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
        if isinstance(value, str):
            parts = value.split("\\")
        else:
            parts = list(value)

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
                    declared_end = elem["end"] + (
                        struct.unpack_from(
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
                            "Некорректный тип "
                            "Basic Grayscale Image Sequence."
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

            diagnostic.append(
                "Basic Grayscale Image Sequence: найдена"
            )

            diagnostic.append(
                f"Коэффициент сжатия: {ratio or 'нет данных'}"
            )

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

            pixel_signature = (
                tag_bytes(0x7FE0, 0x0010)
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
                        "Более 30 экспозиций. "
                        "Файл не загружен частично."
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
                    pixel_signature,
                    item["start"],
                    search_end,
                )

                if pixel_pos < 0:
                    raise ValueError(
                        f"Не найден Pixel Data для "
                        f"экспозиции {len(frames) + 1}."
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
                            "Не подтверждён конец Item "
                            "после массива пикселей."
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
                            "Неожиданные данные "
                            "после Pixel Data."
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
                            f"Не найден тег "
                            f"(0028,{number:04X})."
                        )

                    return struct.unpack_from(
                        "<H", data, field["start"]
                    )[0]

                rows = us(0x0010)
                cols = us(0x0011)
                allocated = us(0x0100)
                stored = us(0x0101)
                highbit = us(0x0102)
                representation = us(0x0103)
                samples = us(0x0002)

                photo = element_text(
                    data,
                    fields.get((0x0028, 0x0004)),
                )

                frame_text = element_text(
                    data,
                    fields.get((0x0028, 0x0008)),
                )

                number_of_frames = int(
                    frame_text or "1"
                )

                if (
                    rows <= 0
                    or cols <= 0
                    or rows * cols > MAX_PIXELS
                ):
                    raise ValueError(
                        "Некорректное разрешение."
                    )

                if (
                    allocated != 16
                    or stored != 16
                    or highbit != 15
                    or representation != 0
                    or samples != 1
                    or number_of_frames != 1
                ):
                    raise ValueError(
                        "Формат экспозиции отличается "
                        "от проверяемого uint16."
                    )

                if photo not in (
                    "MONOCHROME1",
                    "MONOCHROME2",
                ):
                    raise ValueError(
                        "Неизвестная фотометрия."
                    )

                expected = rows * cols * 2

                if pixel["length"] != expected:
                    raise ValueError(
                        "Размер Pixel Data не совпадает "
                        "с разрешением изображения."
                    )

                spacing = read_spacing(
                    element_text(
                        data,
                        fields.get((0x0028, 0x0030)),
                    )
                )

                detector = read_spacing(
                    element_text(
                        data,
                        fields.get((0x0018, 0x1164)),
                    )
                )

                slope = element_text(
                    data,
                    fields.get((0x0028, 0x1053)),
                )

                intercept = element_text(
                    data,
                    fields.get((0x0028, 0x1052)),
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
                    "bits": stored,
                    "ratio": ratio,
                    "slope": slope,
                    "intercept": intercept,
                }

                frames.append(frame)

                diagnostic.append("")
                diagnostic.append(
                    f"Экспозиция №{len(frames)}"
                )
                diagnostic.append(
                    f"Размер: {cols} x {rows}"
                )
                diagnostic.append(
                    f"Фотометрия: {photo}"
                )
                diagnostic.append(
                    f"Pixel Data: {pixel['start']}"
                )
                diagnostic.append(
                    f"Байт: {pixel['length']}"
                )
                diagnostic.append(
                    f"Pixel Spacing: {spacing}"
                )
                diagnostic.append(
                    f"Imager Pixel Spacing: {detector}"
                )
                diagnostic.append(
                    f"Rescale Slope: {slope or 'нет'}"
                )
                diagnostic.append(
                    f"Rescale Intercept: "
                    f"{intercept or 'нет'}"
                )

                pos = next_pos

            if not closed:
                raise ValueError(
                    "Последовательность изображений "
                    "не завершена."
                )

            if not frames:
                raise ValueError(
                    "Не найдено ни одной экспозиции."
                )

            diagnostic.append("")
            diagnostic.append(
                f"Экспозиций: {len(frames)}"
            )
            diagnostic.append(
                f"Неинтерпретированный остаток: "
                f"{size - pos} байт"
            )
            diagnostic.append(
                "Режим: проверочное чтение Дисофт64."
            )
            diagnostic.append(
                "Вложенные служебные SQ "
                "полностью не интерпретированы."
            )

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
            0 < rows * cols <= MAX_PIXELS
            and 1 <= count <= MAX_EXPOSURES
            and samples == 1
            and photo in (
                "MONOCHROME1",
                "MONOCHROME2",
            )
        ):
            raise ValueError(
                "Не поддерживается структура "
                "стандартного DICOM."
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
                    "Неподдерживаемое количество "
                    "страниц TIFF."
                )

            for i, page in enumerate(tif.pages):
                shape = page.shape

                if (
                    len(shape) != 2
                    or shape[0] * shape[1] > MAX_PIXELS
                ):
                    raise ValueError(
                        "Поддерживается только "
                        "монохромный TIFF."
                    )

                photo = (
                    "MONOCHROME1"
                    if int(page.photometric) == 0
                    else "MONOCHROME2"
                )

                frames.append({
                    "kind": "tiff",
                    "index": i,
                    "width": shape[1],
                    "height": shape[0],
                    "photo": photo,
                    "bits": int(page.bitspersample),
                    "spacing": None,
                    "detector": None,
                    "ratio": "",
                })

        return frames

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
                "Не удалось прочесть весь массив."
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

    if raw.ndim != 2:
        raise ValueError(
            "Ожидалось двумерное изображение."
        )

    if raw.size == 0 or raw.size > MAX_PIXELS:
        raise ValueError(
            "Недопустимый размер изображения."
        )

    if not np.isfinite(raw).all():
        raise ValueError(
            "Изображение содержит NaN или Infinity."
        )

    raw = np.ascontiguousarray(raw)
    raw.setflags(write=False)

    return raw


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

    small_width = max(1, w // 5)
    small_height = max(1, h // 5)

    small = cv2.resize(
        image,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA,
    )

    sigma = max(0.8, radius / 5.0)

    small = cv2.GaussianBlur(
        small,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )

    return cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )


def process_image(raw, frame, settings, limits):
    low, high = limits
    span = max(1e-12, high - low)

    image = raw.astype(np.float32)

    image -= low
    image /= span

    if frame["photo"] == "MONOCHROME1":
        image = 1.0 - image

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

    mode = settings["mode"]

    if mode in (1, 2, 3):
        strength = {
            1: 0.35,
            2: 0.65,
            3: 0.90,
        }[mode]

        bg = background_map(image, 45)

        image = (
            image - strength * bg
            + strength * 0.5
        )

    elif mode == 4:
        bg = background_map(image, 65)
        medium = background_map(image, 15)

        detail = image - medium
        broad = medium - bg

        image = (
            0.42
            + detail * 2.3
            + broad * 1.75
            + (bg - 0.5) * 0.20
        )

    elif mode == 5:
        fine = cv2.GaussianBlur(
            image,
            (0, 0),
            1.5,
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

    if mode != 0:
        p1, p2 = robust_limits(image)

        scale = max(0.035, p2 - p1)

        image = (
            (image - (p1 + p2) / 2.0)
            / scale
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

    image = np.clip(image, 0, 1)

    local = settings["local"] / 100.0

    if local > 0:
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

        image = cv2.addWeighted(
            image.astype(np.float32),
            1.0 - local,
            enhanced,
            local,
            0,
        )

    sharp = settings["sharp"] / 100.0

    if sharp > 0:
        blur = cv2.GaussianBlur(
            image,
            (0, 0),
            1.35,
        )

        image = cv2.addWeighted(
            image,
            1.0 + sharp,
            blur,
            -sharp,
            0,
        )

    gamma = 2.0 ** (
        (128 - settings["gamma"]) / 85.0
    )

    image = np.power(
        np.clip(image, 0, 1),
        gamma,
    )

    if settings["negative"]:
        image = 1.0 - image

    display = np.clip(
        image * 255.0,
        0,
        255,
    ).astype(np.uint8)

    return np.ascontiguousarray(display)


class ImageView(QGraphicsView):
    position_changed = Signal(int, int)
    measured = Signal(float, float, float, float)
    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()

        self.graphics_scene = QGraphicsScene(self)
        self.setScene(self.graphics_scene)

        self.pixmap_item = None
        self.marks = []

        self.measuring = False
        self.first_point = None

        self.setBackgroundBrush(QColor("#030508"))

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        self.setDragMode(
            QGraphicsView.ScrollHandDrag
        )

        self.setTransformationAnchor(
            QGraphicsView.AnchorUnderMouse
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
        self.resetTransform()

    def set_image(self, data, reset=False):
        data = np.ascontiguousarray(data)
        h, w = data.shape

        image = QImage(
            data.data,
            w,
            h,
            data.strides[0],
            QImage.Format_Grayscale8,
        ).copy()

        pixmap = QPixmap.fromImage(image)

        if self.pixmap_item is None:
            self.pixmap_item = (
                self.graphics_scene.addPixmap(pixmap)
            )
        else:
            self.pixmap_item.setPixmap(pixmap)

        self.graphics_scene.setSceneRect(
            0, 0, w, h
        )

        if reset:
            self.fit_image()

    def set_orientation(self, settings):
        if self.pixmap_item is None:
            return

        self.resetTransform()

        self.rotate(settings["rotation"])

        self.scale(
            -1 if settings["flip_h"] else 1,
            -1 if settings["flip_v"] else 1,
        )

        self.fit_image()

    def current_zoom(self):
        transform = self.transform()

        return math.hypot(
            transform.m11(),
            transform.m12(),
        )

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

    def original_size(self):
        zoom = self.current_zoom()

        if zoom > 0:
            self.scale(1 / zoom, 1 / zoom)

        self.zoom_changed.emit(
            self.current_zoom()
        )

    def set_measure_mode(self, enabled):
        self.measuring = enabled
        self.first_point = None

        self.setDragMode(
            QGraphicsView.NoDrag
            if enabled
            else QGraphicsView.ScrollHandDrag
        )

        self.viewport().setCursor(
            Qt.CrossCursor
            if enabled
            else Qt.OpenHandCursor
        )

    def wheelEvent(self, event):
        if self.pixmap_item is None:
            return

        factor = (
            1.2
            if event.angleDelta().y() > 0
            else 1 / 1.2
        )

        zoom = self.current_zoom()

        if not 0.005 <= zoom * factor <= 64:
            return

        self.scale(factor, factor)

        self.zoom_changed.emit(
            self.current_zoom()
        )

    def mouseMoveEvent(self, event):
        point = self.mapToScene(
            event.position().toPoint()
        )

        self.position_changed.emit(
            math.floor(point.x()),
            math.floor(point.y()),
        )

        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if self.measuring:
            if event.button() == Qt.RightButton:
                self.first_point = None
                return

            if event.button() == Qt.LeftButton:
                point = self.mapToScene(
                    event.position().toPoint()
                )

                if not self.graphics_scene.sceneRect().contains(
                    point
                ):
                    return

                if self.first_point is None:
                    self.first_point = point

                else:
                    a = self.first_point
                    self.first_point = None

                    self.measured.emit(
                        a.x(), a.y(),
                        point.x(), point.y(),
                    )

                return

        super().mousePressEvent(event)

    def clear_marks(self):
        for item in self.marks:
            self.graphics_scene.removeItem(item)

        self.marks = []
        self.first_point = None

    def add_line(self, coords):
        pen = QPen(QColor("#22e7d6"))
        pen.setWidth(2)
        pen.setCosmetic(True)

        item = self.graphics_scene.addLine(
            *coords,
            pen,
        )

        self.marks.append(item)

    def add_box(self, x, y, w, h):
        pen = QPen(QColor("#ff435c"))
        pen.setWidth(2)
        pen.setCosmetic(True)

        item = self.graphics_scene.addRect(
            x, y, w, h, pen
        )

        self.marks.append(item)


class DefectVision(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(APP_NAME)
        self.resize(1550, 900)

        self.raw = None
        self.limits = None

        self.path = None
        self.stamp = None
        self.frame_index = -1
        self.frames = []

        self.diagnostic = []

        self.record = {}
        self.record_path = None

        self.updating = False
        self.watch_folder = None

        self.watch_states = {}
        self.imported = {}
        self.failed = {}

        self.data_dir = Path(
            QStandardPaths.writableLocation(
                QStandardPaths.AppLocalDataLocation
            )
        ) / "records"

        self.data_dir.mkdir(
            parents=True,
            exist_ok=True,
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

        self.build_ui()
        self.setup_shortcuts()

    def button(self, text, action):
        button = QPushButton(text)
        button.clicked.connect(action)
        return button

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main = QVBoxLayout(central)
        main.setContentsMargins(7, 7, 7, 7)

        title = QLabel(APP_NAME)
        title.setObjectName("title")
        main.addWidget(title)

        toolbar = QHBoxLayout()

        actions = [
            ("Открыть", self.open_files),
            ("Папка", self.open_folder),
            ("Автоимпорт", self.start_watch),
            ("Стоп", self.stop_watch),
            ("Вписать", self.fit_view),
            ("1:1", self.actual_size),
            ("Оригинал", self.reset_processing),
            ("Анализ", self.analyze),
            ("PDF", self.export_pdf),
            ("Диагностика", self.export_diagnostic),
        ]

        for text, action in actions:
            toolbar.addWidget(
                self.button(text, action)
            )

        main.addLayout(toolbar)

        splitter = QSplitter(Qt.Horizontal)
        main.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)

        left_layout.addWidget(
            QLabel("АРХИВ СВАРНЫХ СОЕДИНЕНИЙ")
        )

        self.files = QListWidget()
        self.files.currentRowChanged.connect(
            self.select_file
        )

        left_layout.addWidget(self.files, 2)

        self.frame_label = QLabel(
            "ЭКСПОЗИЦИИ: 0"
        )

        left_layout.addWidget(self.frame_label)

        self.exposures = QListWidget()
        self.exposures.currentRowChanged.connect(
            self.select_frame
        )

        left_layout.addWidget(
            self.exposures, 3
        )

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

        left_layout.addLayout(nav)

        self.reviewed = QCheckBox(
            "Просмотрено оператором"
        )

        self.reviewed.toggled.connect(
            self.review_changed
        )

        left_layout.addWidget(self.reviewed)

        self.progress_label = QLabel(
            "Просмотрено: 0 / 0"
        )

        left_layout.addWidget(
            self.progress_label
        )

        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(210)

        left_layout.addWidget(self.info)

        splitter.addWidget(left)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)

        self.image_title = QLabel(
            "Откройте цифровой радиографический снимок"
        )

        self.image_title.setObjectName(
            "imageTitle"
        )

        center_layout.addWidget(
            self.image_title
        )

        self.view = ImageView()

        self.view.position_changed.connect(
            self.update_gv
        )

        self.view.measured.connect(
            self.add_measurement
        )

        self.view.zoom_changed.connect(
            self.update_zoom
        )

        center_layout.addWidget(self.view, 1)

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

        self.flip_v = QCheckBox(
            "Отразить ↕"
        )

        self.flip_h = QCheckBox(
            "Отразить ↔"
        )

        self.flip_v.toggled.connect(
            self.orientation_changed
        )

        self.flip_h.toggled.connect(
            self.orientation_changed
        )

        orientation.addWidget(self.flip_v)
        orientation.addWidget(self.flip_h)

        orientation.addWidget(
            self.button(
                "Сброс ориентации",
                self.reset_orientation,
            )
        )

        center_layout.addLayout(orientation)

        coordinates = QHBoxLayout()

        self.gv_label = QLabel(
            "X: —    Y: —    GV: —"
        )

        self.zoom_label = QLabel("Масштаб: —")

        coordinates.addWidget(self.gv_label)
        coordinates.addStretch(1)
        coordinates.addWidget(self.zoom_label)

        center_layout.addLayout(coordinates)

        splitter.addWidget(center)

        tabs = QTabWidget()

        process_page = QWidget()
        process_layout = QVBoxLayout(process_page)

        process_layout.addWidget(
            QLabel("РЕЖИМ ОБРАБОТКИ")
        )

        self.mode = QComboBox()
        self.mode.addItems(MODES)

        self.mode.currentIndexChanged.connect(
            self.processing_changed
        )

        process_layout.addWidget(self.mode)

        self.controls = {}

        for key, name, maximum, default in [
            ("gamma", "Гамма-коррекция", 255, 128),
            ("shift", "Сдвиг диапазона", 3800, 1900),
            ("width", "Диапазон", 9000, 4500),
            ("sharp", "Резкость", 300, 0),
            ("noise", "Шумоподавление", 100, 0),
            ("local", "Локальный контраст", 100, 0),
        ]:
            process_layout.addWidget(
                self.make_slider(
                    key,
                    name,
                    maximum,
                    default,
                )
            )

        self.negative = QCheckBox("Негатив")

        self.negative.toggled.connect(
            self.processing_changed
        )

        process_layout.addWidget(self.negative)

        process_layout.addWidget(
            self.button(
                "Высокая энергия",
                self.high_energy,
            )
        )

        process_layout.addWidget(
            self.button(
                "Выравнивание MAX",
                self.max_equalization,
            )
        )

        process_layout.addWidget(
            self.button(
                "Выравнивание PRO",
                self.pro_equalization,
            )
        )

        process_layout.addWidget(
            self.button(
                "Сброс обработки",
                self.reset_processing,
            )
        )

        process_layout.addWidget(
            self.button(
                "Применить ко всем экспозициям",
                self.apply_all,
            )
        )

        process_layout.addStretch(1)

        process_scroll = QScrollArea()
        process_scroll.setWidgetResizable(True)
        process_scroll.setWidget(process_page)

        tabs.addTab(
            process_scroll,
            "Обработка",
        )

        measure_page = QWidget()
        measure_layout = QVBoxLayout(measure_page)

        measure_layout.addWidget(
            QLabel("ИЗМЕРЕНИЯ")
        )

        self.ruler = QCheckBox(
            "Линейка — два щелчка"
        )

        self.ruler.toggled.connect(
            self.view.set_measure_mode
        )

        measure_layout.addWidget(self.ruler)

        measure_layout.addWidget(
            QLabel("Ручной масштаб, мм/px")
        )

        self.scale = QDoubleSpinBox()

        self.scale.setRange(0, 100)
        self.scale.setDecimals(6)
        self.scale.setSingleStep(0.001)
        self.scale.setSpecialValueText(
            "Не задан"
        )

        self.scale.valueChanged.connect(
            self.scale_changed
        )

        measure_layout.addWidget(self.scale)

        self.detector_label = QLabel(
            "Шаг детектора: —"
        )

        self.detector_label.setWordWrap(True)

        measure_layout.addWidget(
            self.detector_label
        )

        measure_layout.addWidget(
            self.button(
                "Очистить измерения",
                self.clear_measurements,
            )
        )

        self.measurements = QPlainTextEdit()
        self.measurements.setReadOnly(True)

        measure_layout.addWidget(
            self.measurements,
            1,
        )

        measure_layout.addWidget(
            QLabel("Порог поиска контрастных областей, %")
        )

        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 100)
        self.threshold.setValue(6)
        self.threshold.setSingleStep(0.5)

        measure_layout.addWidget(self.threshold)

        measure_layout.addWidget(
            self.button(
                "Найти контрастные области",
                self.analyze,
            )
        )

        measure_layout.addWidget(
            self.button(
                "Убрать рамки анализа",
                self.redraw_marks,
            )
        )

        tabs.addTab(
            measure_page,
            "Измерения",
        )

        card_page = QWidget()
        card_layout = QVBoxLayout(card_page)

        card_layout.addWidget(
            QLabel("ОБЩАЯ КАРТОЧКА СТЫКА")
        )

        form = QFormLayout()

        self.card_fields = {}

        for key, name in [
            ("joint", "Стык"),
            ("line", "Линия"),
            ("diameter", "Диаметр"),
            ("thickness", "Толщина"),
            ("welder", "Клеймо"),
            ("report", "Заключение"),
            ("standard", "НД"),
        ]:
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

        self.notes.textChanged.connect(
            self.schedule_save
        )

        card_layout.addWidget(self.notes, 1)

        card_layout.addWidget(
            self.button(
                "Сохранить карточку",
                self.save_record,
            )
        )

        card_layout.addWidget(
            self.button(
                "Проект заключения PDF",
                self.export_pdf,
            )
        )

        tabs.addTab(
            card_page,
            "Стык",
        )

        tabs.setMinimumWidth(285)

        splitter.addWidget(tabs)

        splitter.setSizes([275, 1050, 325])

        self.warning = QLabel(
            "ЭКСПЕРИМЕНТАЛЬНАЯ ВЕРСИЯ. "
            "Сверяйте изображения со штатным ПО. "
            "Автоматическая нормативная оценка "
            "не выполняется."
        )

        self.warning.setObjectName("warning")
        self.warning.setWordWrap(True)

        main.addWidget(self.warning)

        self.statusBar().showMessage(
            "Готово к работе"
        )

    def make_slider(
        self, key, name, maximum, default
    ):
        group = QGroupBox(name)
        layout = QHBoxLayout(group)

        slider = QSlider(Qt.Horizontal)
        spin = QSpinBox()

        slider.setRange(0, maximum)
        spin.setRange(0, maximum)

        slider.setValue(default)
        spin.setValue(default)

        spin.setMinimumWidth(72)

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

    def setup_shortcuts(self):
        self.shortcuts = []

        for key, action in [
            ("Ctrl+O", self.open_files),
            ("Ctrl+S", self.save_record),
            ("Ctrl+P", self.export_pdf),
            ("Ctrl+D", self.export_diagnostic),
            ("F2", self.reset_processing),
            ("F3", self.analyze),
            ("F4", self.fit_view),
            ("F5", self.high_energy),
            ("F6", self.max_equalization),
            ("F7", self.pro_equalization),
            ("F11", self.toggle_fullscreen),
            ("PgDown", lambda: self.step_frame(1)),
            ("PgUp", lambda: self.step_frame(-1)),
        ]:
            shortcut = QShortcut(
                QKeySequence(key),
                self,
            )

            shortcut.activated.connect(action)

            self.shortcuts.append(shortcut)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def fit_view(self):
        self.view.fit_image()

    def actual_size(self):
        self.view.original_size()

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

        first_row = None

        for path in paths:
            row = self.add_file(path)

            if first_row is None:
                first_row = row

        if first_row is not None:
            if self.files.currentRow() == first_row:
                self.select_file(first_row)
            else:
                self.files.setCurrentRow(first_row)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку снимков",
        )

        if not folder:
            return

        try:
            paths = sorted(
                p for p in Path(folder).iterdir()
                if p.is_file()
                and p.suffix.lower() in FORMATS
            )

            for path in paths:
                self.add_file(path)

            if self.files.currentRow() < 0:
                if self.files.count():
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
        }

    def load_record(self):
        self.record_path = self.get_record_path(
            self.path, self.stamp
        )

        record = {
            "card": {},
            "frames": [
                self.new_frame_record()
                for _ in self.frames
            ],
        }

        if self.record_path.exists():
            try:
                loaded = json.loads(
                    self.record_path.read_text(
                        encoding="utf-8"
                    )
                )

                if (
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
                    record = loaded

                    for frame in record["frames"]:
                        settings = dict(
                            DEFAULT_SETTINGS
                        )

                        settings.update(
                            frame.get("settings", {})
                        )

                        frame["settings"] = settings
                        frame.setdefault("notes", "")
                        frame.setdefault("lines", [])
                        frame.setdefault("scale", 0)
                        frame.setdefault(
                            "reviewed", False
                        )

                else:
                    raise ValueError(
                        "Структура карточки не совпадает."
                    )

            except Exception as error:
                raise ValueError(
                    "Не удалось восстановить карточку. "
                    "Исходная карточка не перезаписана.\n"
                    + str(error)
                )

        self.record = record

        self.updating = True

        for key, edit in self.card_fields.items():
            edit.setText(
                str(record["card"].get(key, ""))
            )

        self.updating = False

    def capture_current(self):
        if not self.record or self.updating:
            return

        self.record["card"] = {
            key: edit.text()
            for key, edit in self.card_fields.items()
        }

        if not (
            0 <= self.frame_index
            < len(self.record["frames"])
        ):
            return

        frame = self.record["frames"][
            self.frame_index
        ]

        frame["notes"] = self.notes.toPlainText()
        frame["scale"] = self.scale.value()
        frame["reviewed"] = self.reviewed.isChecked()

        settings = frame["settings"]

        for key, slider in self.controls.items():
            settings[key] = slider.value()

        settings["mode"] = self.mode.currentIndex()
        settings["negative"] = (
            self.negative.isChecked()
        )

        settings["flip_v"] = self.flip_v.isChecked()
        settings["flip_h"] = self.flip_h.isChecked()

    def schedule_save(self, *args):
        if not self.updating and self.record:
            self.save_timer.start(500)

    def save_record(self):
        self.save_timer.stop()

        if not self.record or not self.record_path:
            return True

        try:
            self.capture_current()

            temp = self.record_path.with_suffix(
                ".tmp"
            )

            temp.write_text(
                json.dumps(
                    self.record,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            os.replace(temp, self.record_path)

            return True

        except Exception as error:
            self.statusBar().showMessage(
                "Ошибка сохранения карточки: "
                + str(error)
            )

            return False

    def clear_current(self):
        self.render_timer.stop()
        self.save_timer.stop()

        self.raw = None
        self.limits = None
        self.frames = []
        self.frame_index = -1

        self.record = {}
        self.record_path = None

        self.updating = True

        self.exposures.clear()

        self.info.clear()
        self.notes.clear()
        self.measurements.clear()

        self.reviewed.setChecked(False)
        self.reviewed.setEnabled(False)

        self.scale.setValue(0)

        for edit in self.card_fields.values():
            edit.clear()

        self.view.clear_image()

        self.frame_label.setText("ЭКСПОЗИЦИИ: 0")
        self.progress_label.setText(
            "Просмотрено: 0 / 0"
        )

        self.image_title.setText(
            "Изображение не открыто"
        )

        self.detector_label.setText(
            "Шаг детектора: —"
        )

        self.gv_label.setText("X: —  Y: —  GV: —")

        self.updating = False

    def select_file(self, row):
        if row < 0:
            return

        if not self.save_record():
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

        self.path = path
        self.stamp = None

        self.diagnostic = [
            APP_NAME,
            "ДИАГНОСТИКА ЗАГРУЗКИ",
            datetime.now().isoformat(
                timespec="seconds"
            ),
            "",
        ]

        QApplication.setOverrideCursor(
            Qt.WaitCursor
        )

        try:
            self.stamp = file_stamp(path)

            frames = build_index(
                path,
                self.diagnostic,
            )

            if file_stamp(path) != self.stamp:
                raise ValueError(
                    "Файл изменился во время чтения."
                )

            self.frames = frames

            self.load_record()

            self.updating = True

            for i in range(len(self.frames)):
                self.exposures.addItem(
                    f"Экспозиция №{i + 1:02d}"
                )

            self.updating = False

            self.frame_label.setText(
                f"ЭКСПОЗИЦИИ: {len(self.frames)}"
            )

            self.update_progress()

            self.exposures.setCurrentRow(0)

            self.statusBar().showMessage(
                f"Файл проиндексирован. "
                f"Экспозиций: {len(self.frames)}"
            )

        except Exception as error:
            self.diagnostic.append(
                f"Ошибка: {type(error).__name__}: "
                f"{error}"
            )

            self.record = {}
            self.record_path = None
            self.frame_index = -1
            self.raw = None
            self.frames = []

            self.view.clear_image()

            self.info.setPlainText(
                "Ошибка открытия:\n" + str(error)
            )

            QMessageBox.warning(
                self,
                "Ошибка открытия",
                str(error)
                + "\n\nДля сохранения диагностики "
                "нажмите Ctrl+D.",
            )

        finally:
            self.updating = False
            QApplication.restoreOverrideCursor()

    def select_frame(self, index):
        if (
            self.updating
            or not 0 <= index < len(self.frames)
        ):
            return

        self.capture_current()
        self.render_timer.stop()

        self.raw = None
        self.frame_index = -1

        self.view.clear_image()

        self.reviewed.setEnabled(False)

        try:
            if file_stamp(self.path) != self.stamp:
                raise ValueError(
                    "Исходный файл изменился. "
                    "Откройте его заново."
                )

            frame = self.frames[index]

            raw = load_frame(
                self.path,
                frame,
            )

            if file_stamp(self.path) != self.stamp:
                raise ValueError(
                    "Файл изменился при чтении."
                )

            self.raw = raw
            self.limits = robust_limits(raw)

            self.frame_index = index

            record = self.record["frames"][index]

            self.updating = True

            self.restore_settings(
                record["settings"]
            )

            self.notes.setPlainText(
                record["notes"]
            )

            self.scale.setValue(
                float(record["scale"])
            )

            self.reviewed.setChecked(
                bool(record["reviewed"])
            )

            self.reviewed.setEnabled(True)

            self.updating = False

            self.render_image()

            self.view.set_orientation(
                record["settings"]
            )

            self.redraw_marks()
            self.update_info()

            self.statusBar().showMessage(
                f"Экспозиция {index + 1} "
                f"из {len(self.frames)}"
            )

            self.schedule_save()

        except Exception as error:
            self.raw = None
            self.frame_index = -1

            self.view.clear_image()

            self.updating = True
            self.notes.clear()
            self.measurements.clear()
            self.reviewed.setChecked(False)
            self.reviewed.setEnabled(False)
            self.updating = False

            self.info.setPlainText(
                "Ошибка загрузки экспозиции:\n"
                + str(error)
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

    def restore_settings(self, settings):
        for key, slider in self.controls.items():
            slider.setValue(
                int(settings[key])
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

    def current_frame_record(self):
        if (
            self.frame_index < 0
            or not self.record
        ):
            return None

        return self.record["frames"][
            self.frame_index
        ]

    def processing_changed(self, *args):
        if self.updating or self.raw is None:
            return

        self.capture_current()

        self.render_timer.start(110)
        self.schedule_save()

    def render_image(self):
        if self.raw is None:
            return

        record = self.current_frame_record()

        if record is None:
            return

        try:
            settings = record["settings"]

            display = process_image(
                self.raw,
                self.frames[self.frame_index],
                settings,
                self.limits,
            )

            self.view.set_image(display)

            self.image_title.setText(
                f"Экспозиция №{self.frame_index + 1:02d}"
                f" / {len(self.frames)}"
                f"    [{MODES[settings['mode']]}]"
            )

        except Exception as error:
            self.statusBar().showMessage(
                "Ошибка обработки: " + str(error)
            )

            self.diagnostic.append(
                "Ошибка обработки: " + str(error)
            )

    def set_profile(self, mode, sharp, noise, local):
        record = self.current_frame_record()

        if record is None:
            return

        settings = record["settings"]

        settings.update({
            "mode": mode,
            "gamma": 128,
            "shift": 1900,
            "width": 4500,
            "sharp": sharp,
            "noise": noise,
            "local": local,
            "negative": False,
        })

        self.updating = True
        self.restore_settings(settings)
        self.updating = False

        self.processing_changed()

    def high_energy(self):
        self.set_profile(4, 20, 10, 10)

    def max_equalization(self):
        self.set_profile(3, 15, 5, 5)

    def pro_equalization(self):
        self.set_profile(5, 15, 10, 12)

    def reset_processing(self):
        self.set_profile(0, 0, 0, 0)

    def apply_all(self):
        record = self.current_frame_record()

        if record is None:
            return

        self.capture_current()

        answer = QMessageBox.question(
            self,
            "Применение настроек",
            "Применить обработку и ориентацию "
            f"ко всем {len(self.frames)} экспозициям?\n\n"
            "Измерения и примечания сохранятся.",
        )

        if answer != QMessageBox.Yes:
            return

        settings = dict(record["settings"])

        for entry in self.record["frames"]:
            entry["settings"] = dict(settings)

        self.save_record()

        self.statusBar().showMessage(
            "Настройки применены ко всем экспозициям."
        )

    def orientation_changed(self, *args):
        if self.updating or self.raw is None:
            return

        self.capture_current()

        self.view.set_orientation(
            self.current_frame_record()["settings"]
        )

        self.schedule_save()

    def rotate_image(self, angle):
        record = self.current_frame_record()

        if record is None:
            return

        settings = record["settings"]

        settings["rotation"] = (
            settings["rotation"] + angle
        ) % 360

        self.view.set_orientation(settings)

        self.schedule_save()

    def reset_orientation(self):
        record = self.current_frame_record()

        if record is None:
            return

        self.updating = True

        self.flip_v.setChecked(False)
        self.flip_h.setChecked(False)

        record["settings"]["rotation"] = 0

        self.updating = False

        self.orientation_changed()

    def step_frame(self, step):
        if not self.frames:
            return

        index = self.exposures.currentRow() + step

        if 0 <= index < len(self.frames):
            self.exposures.setCurrentRow(index)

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

        for i, entry in enumerate(
            self.record["frames"]
        ):
            done = bool(entry.get("reviewed"))

            if done:
                reviewed += 1

            item = self.exposures.item(i)

            if item:
                item.setText(
                    ("✓ " if done else "○ ")
                    + f"Экспозиция №{i + 1:02d}"
                )

                item.setForeground(
                    QColor(
                        "#69e6aa"
                        if done
                        else "#dce8f6"
                    )
                )

        self.progress_label.setText(
            f"Просмотрено: {reviewed} / {total}"
        )

    def update_info(self):
        if self.raw is None:
            return

        frame = self.frames[self.frame_index]

        h, w = self.raw.shape

        spacing = frame.get("spacing")
        detector = frame.get("detector")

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

        text = (
            f"{source}\n"
            f"Размер: {w} × {h}\n"
            f"Тип: {self.raw.dtype}\n"
            f"{frame['photo']}\n"
            f"GV MIN: {self.raw.min():.3f}\n"
            f"GV MAX: {self.raw.max():.3f}\n"
            f"GV MEAN: {self.raw.mean():.3f}\n"
            f"Pixel spacing:\n"
            f"{spacing_text(spacing)}\n"
            f"Детектор:\n"
            f"{spacing_text(detector)}"
        )

        if frame.get("ratio"):
            text += (
                "\nКоэффициент сжатия: "
                + str(frame["ratio"])
                + "\nТребуется проверка истории."
            )

        self.info.setPlainText(text)

        self.detector_label.setText(
            "Шаг детектора: "
            + spacing_text(detector)
            + "\nМасштаб объекта отдельно "
            "не подтверждён."
        )

    def update_gv(self, x, y):
        if self.raw is None:
            return

        h, w = self.raw.shape

        if 0 <= x < w and 0 <= y < h:
            value = self.raw[y, x]

            self.gv_label.setText(
                f"X: {x}    Y: {y}    "
                f"GV исходный: {float(value):.3f}"
            )

        else:
            self.gv_label.setText(
                "X: —    Y: —    GV: —"
            )

    def update_zoom(self, zoom):
        self.zoom_label.setText(
            f"Масштаб: {zoom * 100:.1f}%"
        )

    def add_measurement(self, x1, y1, x2, y2):
        record = self.current_frame_record()

        if record is None:
            return

        coords = [x1, y1, x2, y2]

        record["lines"].append(coords)

        self.redraw_marks()
        self.schedule_save()

    def measurement_text(self, line, scale):
        x1, y1, x2, y2 = line

        px = math.hypot(x2 - x1, y2 - y1)

        result = f"{px:.2f} px"

        if scale > 0:
            result += (
                f" = {px * scale:.3f} мм "
                "(ручной масштаб)"
            )

        return result

    def redraw_marks(self):
        self.view.clear_marks()

        record = self.current_frame_record()

        if record is None:
            return

        texts = []

        for i, line in enumerate(record["lines"]):
            self.view.add_line(line)

            texts.append(
                f"{i + 1}. "
                + self.measurement_text(
                    line,
                    self.scale.value(),
                )
            )

        self.measurements.setPlainText(
            "\n".join(texts)
        )

    def scale_changed(self, *args):
        if self.updating:
            return

        self.capture_current()
        self.redraw_marks()
        self.schedule_save()

    def clear_measurements(self):
        record = self.current_frame_record()

        if record is None:
            return

        record["lines"] = []

        self.redraw_marks()
        self.schedule_save()

    def analyze(self):
        if self.raw is None:
            return

        self.redraw_marks()

        QApplication.setOverrideCursor(
            Qt.WaitCursor
        )

        try:
            image = self.raw.astype(np.float32)

            low = float(image.min())
            high = float(image.max())

            span = high - low

            if span <= 0:
                raise ValueError(
                    "Нет контраста изображения."
                )

            background = cv2.blur(
                image,
                (51, 51),
            )

            difference = cv2.absdiff(
                image,
                background,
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
                "Ошибка анализа",
                str(error),
            )

        finally:
            QApplication.restoreOverrideCursor()

    def start_watch(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку экспорта Дисофт64",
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
        if not self.watch_folder:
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
                    or path.suffix.lower()
                    not in FORMATS
                ):
                    continue

                stamp = file_stamp(path)

                if stamp[0] == 0:
                    continue

                if self.imported.get(path) == stamp:
                    continue

                if self.failed.get(path) == stamp:
                    continue

                previous = self.watch_states.get(
                    path
                )

                self.watch_states[path] = stamp

                if previous != stamp:
                    continue

                diagnostic = []

                try:
                    frames = build_index(
                        path,
                        diagnostic,
                    )

                    test = load_frame(
                        path,
                        frames[0],
                    )

                    del test

                    if file_stamp(path) != stamp:
                        continue

                    self.imported[path] = stamp

                    row = self.add_file(path)

                    if self.files.currentRow() < 0:
                        self.files.setCurrentRow(row)

                    self.statusBar().showMessage(
                        f"Импортирован файл: "
                        f"{path.name}, "
                        f"экспозиций: {len(frames)}"
                    )

                except Exception:
                    if file_stamp(path) == stamp:
                        self.failed[path] = stamp
                        self.add_file(path)

            except OSError:
                continue

    def export_diagnostic(self):
        lines = list(self.diagnostic)

        if not lines:
            lines = [
                APP_NAME,
                "Нет результатов открытия файла.",
            ]

        if self.raw is not None:
            lines.extend([
                "",
                "ТЕКУЩАЯ ЭКСПОЗИЦИЯ",
                f"Номер: {self.frame_index + 1}",
                f"Размер: {self.raw.shape}",
                f"Тип: {self.raw.dtype}",
                f"GV MIN: {self.raw.min()}",
                f"GV MAX: {self.raw.max()}",
                f"GV MEAN: {self.raw.mean():.5f}",
                f"Количество экспозиций: "
                f"{len(self.frames)}",
            ])

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить диагностику",
            str(
                Path.home()
                / "DefectVision_Diagnostic_1_3.txt"
            ),
            "Текстовый файл (*.txt)",
        )

        if not target:
            return

        if not target.lower().endswith(".txt"):
            target += ".txt"

        try:
            if (
                self.path
                and Path(target).resolve()
                == self.path.resolve()
            ):
                raise ValueError(
                    "Нельзя перезаписать снимок."
                )

            Path(target).write_text(
                "\n".join(lines),
                encoding="utf-8-sig",
            )

            self.statusBar().showMessage(
                "Диагностика сохранена."
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Ошибка сохранения",
                str(error),
            )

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
                "Ошибка",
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
            if Path(target).resolve() == self.path.resolve():
                raise ValueError(
                    "Нельзя перезаписать снимок."
                )

            card = self.record["card"]

            def esc(value):
                return html.escape(
                    str(value)
                ).replace("\n", "<br>")

            rows = []

            for i, frame in enumerate(
                self.record["frames"]
            ):
                measurements = [
                    self.measurement_text(
                        line,
                        frame.get("scale", 0),
                    )
                    for line in frame.get("lines", [])
                ]

                review = (
                    "Просмотрено"
                    if frame.get("reviewed")
                    else "НЕ ПРОСМОТРЕНО"
                )

                rows.append(
                    "<tr>"
                    f"<td>{i + 1}</td>"
                    f"<td>{esc(review)}</td>"
                    f"<td>{esc(frame.get('notes', ''))}</td>"
                    f"<td>{esc(chr(10).join(measurements))}</td>"
                    "</tr>"
                )

            reviewed = sum(
                bool(f.get("reviewed"))
                for f in self.record["frames"]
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
                font-size: 16pt;
                text-align: center;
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

            <p>Заключение №:
            {esc(card.get("report", ""))}</p>

            <p>Линия:
            {esc(card.get("line", ""))}</p>

            <p>Сварное соединение:
            {esc(card.get("joint", ""))}</p>

            <p>Диаметр:
            {esc(card.get("diameter", ""))}</p>

            <p>Толщина стенки:
            {esc(card.get("thickness", ""))}</p>

            <p>Клеймо сварщика:
            {esc(card.get("welder", ""))}</p>

            <p>Нормативный документ:
            {esc(card.get("standard", ""))}</p>

            <p>Файл: {esc(self.path.name)}</p>

            <p>Всего экспозиций: {len(self.frames)}.
            Просмотрено оператором: {reviewed}.</p>

            <table>
            <tr>
            <th>№</th>
            <th>Статус</th>
            <th>Описание оператора</th>
            <th>Измерения</th>
            </tr>
            {''.join(rows)}
            </table>

            <p>Решение специалиста:
            _______________________________</p>

            <p>Контроль произвёл:
            _______________________________</p>

            <p>Заключение выдал:
            _______________________________</p>

            <p>Проверено:
            _______________________________</p>

            <p>Автоматическая нормативная оценка
            не выполнялась. Масштаб и измерения
            требуют проверки. Документ сформирован
            экспериментальной программой.</p>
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
        if not self.save_record():
            answer = QMessageBox.question(
                self,
                "Карточка не сохранена",
                "Закрыть программу без сохранения?",
            )

            if answer != QMessageBox.Yes:
                event.ignore()
                return

        self.watch_timer.stop()

        event.accept()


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
    font-size: 24px;
    font-weight: bold;
    padding: 5px;
}

QLabel#imageTitle {
    color: #8cdaff;
    font-size: 15px;
    font-weight: bold;
    padding: 5px;
    background: #172535;
}

QLabel#warning {
    color: #fbbf24;
    background: #332712;
    border: 1px solid #73551c;
    padding: 7px;
    border-radius: 4px;
}

QPushButton {
    background: #223650;
    border: 1px solid #385574;
    padding: 8px;
    border-radius: 5px;
}

QPushButton:hover {
    background: #315a82;
    border: 1px solid #4ba6d6;
}

QPushButton:pressed {
    background: #0369a1;
}

QListWidget {
    background: #111d2c;
    border: 1px solid #344962;
    border-radius: 5px;
    padding: 3px;
}

QListWidget::item {
    padding: 7px;
}

QListWidget::item:selected {
    background: #07577f;
    color: white;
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

QGroupBox {
    border: 1px solid #31465f;
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 12px;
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
    padding: 9px;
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

QStatusBar {
    background: #172535;
    color: #86efac;
}

QGraphicsView {
    border: 1px solid #3a4e67;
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

        error_file = error_dir / "DefectVision_Error.txt"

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
