"""RedUsersLab 1.5.7.0 PRO · Алексей Ефесов. Local tools for reviewed indications."""
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QDialog, QLabel,
                               QLineEdit, QMessageBox)
import DefectCards as cards
import DefectVision as dv
import SmartPorosity as sp


def number(v):
    s = f"{v:.3f}".rstrip("0")
    return (s+"0" if s.endswith(".") else s).replace(".", ",")


def measure(shape, box, scale):
    x, y, a, b = box
    if not (0 <= x < a <= shape[1] and 0 <= y < b <= shape[0]):
        raise ValueError("Рамка выходит за границы кадра.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Сначала задайте масштаб в мм/пиксель в параметрах измерений.")
    return sorted(((a-x)*scale, (b-y)*scale))


def quality(raw):
    a = np.asarray(raw)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Нужна конечная двумерная матрица GV.")
    lo, hi = a.min(), a.max()
    p, q = np.percentile(a, [1, 99])
    ends = np.mean((a == lo) | (a == hi))
    return float(lo), float(hi), float(p), float(q), float(ends)


def show_quality(w):
    if w.raw is None:
        return w.info_message("Откройте экспозицию.")
    parts = []
    for label, a in (("Весь кадр", w.raw), ("Выделенная область", w.roi_array())):
        if a is None:
            continue
        lo, hi, p, q, ends = quality(a)
        msg = (f"{label}  ·  {a.shape[1]} × {a.shape[0]} px\n"
               f"GV от {lo:g} до {hi:g}   ·   P1–P99 от {p:.1f} до {q:.1f}\n"
               f"Доля пикселей с минимумом или максимумом кадра/области  {ends:.2%}")
        if p == q:
            msg += "\nПочти нет разброса GV. Проверьте область."
        elif ends > .05:
            msg += "\nМного крайних значений. Проверьте фон и возможное насыщение."
        parts.append(msg)
    if len(parts) == 1:
        parts.append("Выделите область инструментом «Область», чтобы исключить фон.")
    parts.append("Порог 5% — подсказка. По экстремумам нельзя установить пересвет "
                 "или годность. Эталон и шов проверьте на исходном кадре.")
    w.info_message("\n\n".join(parts))


def make_crop(raw, box, directory):
    x, y, a, b = box
    measure(raw.shape, box, 1)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Некорректный формат GV.")
    left, top = max(0, x-32), max(0, y-32)
    pixels = np.ascontiguousarray(raw[top:b+32, left:a+32])
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            np.save(stream, pixels, allow_pickle=False)
        name = hashlib.sha256(tmp.read_bytes()).hexdigest()+".npy"
        os.replace(tmp, directory/name)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(file=name, origin=[left, top], shape=list(pixels.shape),
                dtype=str(pixels.dtype))


def identity(card):
    fields = ("type", "count", "size", "mark", "pore", "interval", "location",
              "exposure", "bbox", "scale_mm", "position_mm", "sum_mm")
    return hashlib.sha256(json.dumps([card.get(k) for k in fields],
                                     ensure_ascii=False).encode()).hexdigest()


def rebuild(directory):
    """Only still-confirmed cards are included. Cached arrays alone carry no label."""
    out = directory / "AI_Pro"
    out.mkdir(exist_ok=True)
    seen, bad = set(), 0
    with tempfile.NamedTemporaryFile(mode="w", dir=out, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for path in sorted(directory.glob("*.json")):
                if not re.fullmatch("[a-f0-9]{64}", path.stem):
                    continue
                try:
                    record = json.loads(path.read_text(encoding="utf-8-sig"))
                    for idx, frame in enumerate(record["frames"], 1):
                        for card in frame.get("defect_cards", []):
                            sample = card.get("sample")
                            if not sample:
                                continue
                            name = sample["file"]
                            if (card.get("confirmed_hash") != identity(card)
                                    or idx != card["exposure"]
                                    or not re.fullmatch("[a-f0-9]{64}\\.npy", name)
                                    or not (out/name).is_file()
                                    or hashlib.sha256((out/name).read_bytes()).hexdigest() != name[:-4]):
                                bad += 1
                                continue
                            key = (name, tuple(card["bbox"]), card["type"])
                            if key in seen:
                                continue
                            seen.add(key)
                            row = dict(sample, source=path.stem, frame=idx,
                                       bbox=card["bbox"], label=card["type"].split()[0],
                                       scale_mm=card["scale_mm"], size=card["size"],
                                       mark=card["mark"], source_name=card["source_name"])
                            f.write(json.dumps(row, ensure_ascii=False)+"\n")
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    bad += 1
        os.replace(tmp, out/"index.jsonl")
    finally:
        tmp.unlink(missing_ok=True)
    return len(seen), bad


def dataset(w):
    try:
        if not w.save_record():
            return
        n, bad = rebuild(w.data_dir)
        folder = w.data_dir/"AI_Pro"
        w.info_message(f"Подтверждённых примеров в index.jsonl — {n}. "
                       f"Ошибок или изменённых меток — {bad}.\n{folder}\n"
                       "После правки или удаления карточек обновите индекс перед обучением. "
                       "Фрагменты без строки в индексе не используйте. Файлы остаются локально.")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
    except Exception as e:
        w.error(str(e))


def readings(record):
    rows, skipped = [], 0
    for frame in record["frames"]:
        for card in frame.get("defect_cards", []):
            if card["type"].split()[0] != "Aa":
                continue
            if (not card.get("sum_mm") or card.get("count") != 1
                    or card.get("sum_hash") != identity(card)):
                skipped += 1
                continue
            rows.extend(sp.readings(card["position_mm"]+" "+card["sum_mm"]))
    return rows, skipped


def summary(record):
    rows, skipped = readings(record)
    text = "∑ Aa  ·  "
    if rows:
        total, start, n = sp.maximum100(rows)
        text += (f"{number(total/1000)} мм   ·   {n} из {len(rows)}   ·   "
                 f"[{number(start/1000)} – {number(start/1000+100)}) мм")
        if len(set(map(tuple,rows))) < len(rows):
            text += "   ⚠ Возможный дубль"
    else:
        text += "нет замеров с координатой"
    return text + f"   ·   пропущено Aa {skipped}"


def start(w):
    if w.raw is None or w.space_held:
        return w.info_message("Откройте кадр и отпустите пробел.")
    if w.scale.value() <= 0:
        return w.info_message("Сначала задайте масштаб в мм/пиксель.")
    if w.review.active:
        w.review.toggle.setChecked(False)
    w.tool("roi")
    w.view.picking = "pro"
    w.pro_token = (w.file_token, w.frame_token)
    w.view.setFocus()
    w.statusBar().showMessage("Обведите одну индикацию · правая кнопка отменяет выделение")


def finish(w, data):
    w.tool("pan")
    try:
        def check():
            if w.pro_token != (w.file_token, w.frame_token) or w.raw is None or w.space_held:
                raise ValueError("Сменился кадр. Повторите выделение.")
            dv.verify_source(w.path, w.stamp)
        check()
        box = list(map(int, data))
        scale = w.scale.value()
        width, length = measure(w.raw.shape, box, scale)
        frame = w.current_record()
        prev = frame.get("defect_cards", [])
        if any(c.get("bbox")==box for c in prev):
            raise ValueError("Эта рамка уже есть в карточках экспозиции.")
        card = dict(interval=[0,0], location=1, type="", count=1, mark="", note="",
                    exposure=w.index+1, bbox=box, scale_mm=scale, source_name=Path(w.path).name,
                    size=number(width)+"x"+number(length))
        d = cards.Editor(w, card)
        d.setWindowTitle(f"Обвести дефект  ·  кадр {w.index+1}  ·  {scale:g} мм/px")
        form = d.layout()
        def add(*a):
            form.insertRow(form.rowCount()-1, *a)
        add(QLabel("Размер по осям рамки. Для наклонных индикаций уточните по линейке."))
        pos, size = QLineEdit(), QLineEdit()
        pos.setPlaceholderText("На общей шкале шва, мм")
        size.setPlaceholderText("Вклад одной поры, мм")
        if frame.get("ruler"):
            x,y,a,b = box
            try:
                p = cards.project(frame["ruler"], [(x+a)/2, (y+b)/2]*2)[0]
                pos.setText(number(p))
            except ValueError:
                pass
        add("Координата Aa",pos)
        add("Размер для ∑",size)
        include = QCheckBox("Учесть эту пору один раз на общей шкале")
        add(include)
        def sync(*args):
            form.setRowVisible(d.bounds[0], d.location.currentIndex()!=1)
            form.setRowVisible(d.bounds[1], d.location.currentIndex()==0)
            form.setRowVisible(d.pore, d.kind.currentText().startswith("Ac "))
            ok = d.kind.currentText().startswith("Aa ") and d.count.value()==1
            if not ok:
                include.setChecked(False)
            for obj in (include,pos,size):
                obj.setEnabled(ok)
                form.setRowVisible(obj,ok)
            if ok and not size.isModified():
                vals = re.split("[×хx]", d.size.text().replace(",","."))
                try:
                    size.setText(number(max(map(float,vals))))
                except ValueError:
                    size.clear()
        d.location.currentIndexChanged.connect(sync)
        d.kind.currentTextChanged.connect(sync)
        d.count.valueChanged.connect(sync)
        d.size.textChanged.connect(sync)
        sync()
        train = QCheckBox("Сохранить подтверждённый фрагмент GV локально для ИИ")
        train.setChecked(True)
        train.setToolTip("Фрагмент исходных пикселей с полями 32 px. Используйте Анализ → Обновить и открыть набор ИИ.")
        add(train)
        d.save.setText("Подтвердить карточку")
        while d.exec() == QDialog.Accepted:
            check()
            if w.scale.value()!=scale or frame is not w.current_record():
                raise ValueError("Изменился масштаб или кадр.")
            item = d.card.copy()
            if not d.save.isEnabled() or not item["size"] or any(
                    float(x.replace(",", ".")) <= 0 for x in re.split("[×хx]",item["size"])):
                w.info_message("Уточните тип, положительный размер и знак.")
                continue
            if include.isChecked():
                try:
                    pair, = sp.readings(pos.text()+" "+size.text())
                except ValueError:
                    w.info_message("Проверьте координату и размер поры, до трёх знаков после запятой.")
                    continue
                if pair in readings(w.record)[0] and QMessageBox.question(
                        d,"Возможный дубль","Такой замер уже есть. Это другая пора?",
                        QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                    continue
                item.update(position_mm=pos.text().strip(),sum_mm=size.text().strip())
                item["sum_hash"] = identity(item)
            if train.isChecked() and item["count"] != 1:
                w.info_message("Для набора ИИ подтвердите одну индикацию на рамку или отключите сохранение фрагмента.")
                continue
            if train.isChecked():
                item["sample"] = make_crop(w.raw, box, w.data_dir/"AI_Pro")
                item["confirmed_hash"] = identity(item)
            check()
            w.apply_change("defect_cards", [*prev,item])
            if item in frame.get("defect_cards",[]):
                w.statusBar().showMessage("Карточка сохранена. Excel без изменений.  "+summary(w.record),9000)
                w.show_cards()
            break
        d.deleteLater()
    except Exception as exc:
        w.error(str(exc))
