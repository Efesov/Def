"""RedUsersLab 1.5.6.0 CLEAN PRO • © Алексей Ефесов.
Display filters only. The three compact ONNX networks operate on an 8-bit
weld overview. Never write these results into raw pixels or measurements.
"""

import base64
import threading
import weakref
import zlib
import cv2 as c
import numpy as np

MAX = 11
CLEAN = (12, 13, 14, 15, 16)
NAMES = (
    "MAX · выравнивание",
    "CLEAN · баланс",
    "CLEAN · акцент",
    "CLEAN · мягкий",
    "CLEAN · фокус",
    "CLEAN PRO · детали",
)
PARAMS = (
    ("max_gamma", "Гамма MAX", 0, 255, 127),
    ("max_shift", "Сдвиг MAX", 0, 2818, 1992),
    ("max_width", "Диапазон MAX", 1, 17505, 14929),
)


def values(record):
    def checked(k, lo, hi, default):
        value = record.get(k)
        return value if type(value) is int and lo <= value <= hi else default

    return tuple(checked(k, lo, hi, d) for k, _, lo, hi, d in PARAMS)


def clip(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def bl(x, s):
    return c.GaussianBlur(x, (0, 0), s)


def blur(a, s):
    if s < 4:
        return c.GaussianBlur(a, (0, 0), s)
    for i in range(3):
        a = c.blur(a, (2 * s + 1, 2 * s + 1))
    return a


def feats(a):
    yield a
    yield a * a / 255
    for s in [1.25, 4, 12, 28, 58, 115]:
        m = blur(a, s)
        d = a - m
        rms = np.sqrt(np.maximum(blur(a * a, s) - m * m, 0) + 1.0)
        yield d
        yield d / (rms + 4) * 15
        yield np.tanh(d / 22) * 22
        yield d * (a / 255)
        yield d / (rms + 15) * 40
        yield d / (rms + 5) * (m / 5)
        yield rms
        yield d / np.sqrt(blur(abs(d), s) + 0.3)


MAX_WEIGHTS = np.array(
    [
        1.1336633391743083,
        -0.43680935768807794,
        -0.1946859948347514,
        -0.4139859490100783,
        -0.1697235089852331,
        -0.18282870218922526,
        -0.37386832672276016,
        -1.1836483283032018,
        -1.4222046725707058,
        -0.021772634430845993,
        0.14352737427715148,
        0.9478677932776498,
        1.0278847257911155,
        -0.3178392862790464,
        0.9862537714542954,
        -0.6118838241818374,
        0.7278924188764118,
        0.23156606170005095,
        -1.6172094323152753,
        0.9712505827370613,
        0.5683225193489361,
        -0.7682077726456449,
        0.3118138399695404,
        1.6462987237252478,
        -0.06578001931079305,
        -0.2739560921422609,
        -0.07415126960486067,
        1.050710268823425,
        -0.26528282354767263,
        0.2861312798841495,
        2.7948508595500248,
        0.49346225042463415,
        0.17423916316860852,
        -0.9480457019400281,
        -0.5284231760000361,
        -0.5573335899980177,
        -0.9356660409557863,
        0.8129328212371743,
        1.7753011533831855,
        -2.983946656967133,
        -0.5319377785330395,
        -0.12178061045699672,
        -0.5237131251206046,
        -3.310397426872007,
        -0.2577206962486083,
        0.667518988940569,
        1.4283765489030629,
        3.5685114678996785,
        -0.3286713900215333,
        -2.4869508084959238,
    ],
    dtype=np.float32,
)


def max_plane(a, overview, q, active0):
    b = np.full(a.shape, 64, np.float32)
    for z, x in zip(MAX_WEIGHTS, feats(a)):
        b += z * x
    active = np.clip(blur(active0, 40) * 2, 0, 1)
    base = blur(b, 34)
    b = b + 1.4 - q * active * (0.49 * (base - 98) + 0.24 * (b - base))
    if q > 0:
        b = (1 - 0.36 * q * active) * b + 0.36 * q * active * overview
    top = 242 - 28 * q
    b = np.where(b > top, top + (255 - top) * np.tanh((b - top) / (255 - top)), b)
    b = np.where(b < 15, 15 + 15 * np.tanh((b - 15) / 15), b)
    return clip(64 + (b - 64) * np.clip(blur(active0, 115) * 200, 0, 1))


def max_lut(params):
    gamma, shift, width = params
    linear = (
        (np.arange(256, dtype=float) - 128) * (14929 / width)
        + 128
        + (1992 - shift) * 0.095
    )
    return clip(255 * np.clip(linear / 255, 0, 1) ** (2 ** ((127 - gamma) / 100)))


# One shared CPU network. Serialise setInput/forward across render workers.
_lock = threading.Lock()
_net = None


def predict(z):
    global _net
    with _lock:
        if _net is None:
            data = zlib.decompress(base64.b64decode(_ONNX))
            net = c.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
            net.setPreferableBackend(c.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(c.dnn.DNN_TARGET_CPU)
            _net = net
        h, w = z.shape
        out = np.empty((3, h, w), np.float32)
        # Even origins keep the U-Net pooling grid aligned. Discard its halo.
        tile = 320
        padded = c.copyMakeBorder(
            z, 16, 16 + (-h) % tile, 16, 16 + (-w) % tile, c.BORDER_REFLECT
        )
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                src = np.ascontiguousarray(padded[y : y + 352, x : x + 352])
                _net.setInput(src[None, None])
                result = _net.forward()[0]
                target = out[:, y : y + tile, x : x + tile]
                target[:] = result[
                    :, 16 : 16 + target.shape[1], 16 : 16 + target.shape[2]
                ]
        return out


def clean_planes(img):
    b = img.astype(np.float32)
    trend = bl(b, 11)
    vs = []
    for y in predict((b - trend) / 20):
        pred = y * 20 + trend
        pred += bl(b - pred, 5)
        vs.append(pred)

    r, u, n = vs
    # protect structured details in the high band
    v = 0.4 * r + 0.4 * u + 0.2 * n
    low = bl(b, 1.3)
    band = low - bl(b, 4.2)
    s = c.blur(abs(b - bl(b, 0.85)), (19, 19)) * 1.5 + 1.6
    protect = np.clip((abs(band) / s - 1.0) * 0.62, 0, 1)
    base = b + np.clip(v - b, -10, 10) * (0.86 - 0.65 * protect)
    coarse = bl(base, 3.8) - bl(base, 16)
    micro = bl(base, 0.86) - bl(base, 3.8)
    # smooth compression near black and white
    clean = base + 15 * np.tanh(coarse / 37) + 14 * np.tanh(micro / 24)
    sharp = bl(base, 0.7) - bl(base, 2.1)
    extra = (
        base
        + 19 * np.tanh(coarse / 33)
        + 19 * np.tanh(micro / 21)
        + 9 * np.tanh(sharp / 12)
    )
    # Bounded residual, reduced where the models disagree or the edge is steep.
    disagreement = np.maximum(abs(r - u), np.maximum(abs(r - n), abs(u - n)))
    trust = 1 / (1 + disagreement / 4)
    detail = bl(b, 0.65) - bl(b, 2.4)
    edge = 1 / (1 + (detail / 18) ** 2)
    pro = b + np.clip(
        (base - b) * trust * 0.62
        + edge * (9 * np.tanh(detail / 11) + 12 * np.tanh(coarse / 32)),
        -14,
        14,
    )
    return [clip(clean), clip(extra)] + refine(b, [clip(x) for x in vs]) + [clip(pro)]


def refine(b, a):
    b = b.astype("f")
    r, u, n = np.asarray(a[:3], dtype=np.float32)
    soft = (r + u + n) * 0.33333333
    sm = bl(soft, 1.05)
    mid = bl(sm, 2.7)
    lo = bl(mid, 7)
    trend = bl(lo, 21)
    small = sm - mid
    sig = bl(np.minimum(abs(small), 9), 6) * 1.23 + 1.6
    prot = np.clip((abs(small) / sig - 1.05) * 0.69, 0, 1)
    structure = mid - lo
    long = lo - trend
    # favor coherent edges and compact peaks over grain
    vx = c.Sobel(sm, c.CV_32F, 1, 0)
    vy = c.Sobel(sm, c.CV_32F, 0, 1)
    coh = c.magnitude(bl(vx * vx - vy * vy, 4), bl(2 * vx * vy, 4)) / (
        bl(vx * vx + vy * vy, 4) + 45
    )
    wt = np.maximum(prot, coh * 0.78)
    fine = small * (0.4 + wt * 0.95) + (b - sm) * (0.12 + wt * 0.83)
    base = mid + fine
    tone = 128 + (base - 128) * 0.89
    lift = 19 * np.tanh(long / 30) + 14 * np.tanh(structure / 21)
    smooth = tone + lift
    detail = tone + lift + wt * 15 * np.tanh((b - mid) / 16)
    return [clip(smooth), clip(detail)]


def layers(raw, photo, overview, maximum):
    """Bound working memory on large frames by processing overlapping strips."""
    h, w = raw.shape
    lo, hi = float(raw.min()), float(raw.max())
    if hi <= lo:
        return (overview,) * (1 if maximum else len(CLEAN))
    if maximum:
        inverse = photo == "MONOCHROME1"
        flat_value = hi if inverse else lo
        denom = hi if inverse and lo >= 0 else hi - lo
        q = float(
            np.clip(
                (0.84 - np.count_nonzero(raw == flat_value) / raw.size) / 0.58, 0, 1
            )
        )

    def block(sl):
        if not maximum:
            return clean_planes(overview[sl])
        part = raw[sl]
        a = part.astype(np.float32)
        a = ((hi - a) if inverse else (a - lo)) / denom * 255
        return (max_plane(a, overview[sl], q, (part != flat_value).astype(np.float32)),)

    if raw.size <= 3600000:
        return block(np.s_[:, :])
    outputs = tuple(
        np.empty_like(overview) for _ in range(1 if maximum else len(CLEAN))
    )
    margin = 736 if maximum else 176
    for y in range(0, h, 1024):
        for x in range(0, w, 1024):
            top, left = max(0, y - margin), max(0, x - margin)
            part = block(np.s_[top : y + 1024 + margin, left : x + 1024 + margin])
            for dest, a in zip(outputs, part):
                dest[y : y + 1024, x : x + 1024] = a[
                    y - top : y - top + 1024, x - left : x - left + 1024
                ]
    return outputs


class FrameCache:
    """Only retain the latest group of display layers for an immutable exposure."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entry = None

    def get(self, raw, key, compute):
        if raw.flags.writeable or raw.size > 10000000:
            return compute()
        with self.lock:
            if self.entry is not None:
                ref, old, planes = self.entry
                if ref() is raw and key == old:
                    return planes
                self.entry = None
                del planes
            planes = compute()
            self.entry = weakref.ref(raw), key, planes
            return planes


def render(raw, photo, mode, strength, settings, make_overview, make_base, key):
    maximum = mode == MAX
    cache = settings.get("_vision_cache") or FrameCache()
    planes = cache.get(
        raw, (maximum, photo, key), lambda: layers(raw, photo, make_overview(), maximum)
    )
    if maximum:
        result = c.LUT(planes[0], max_lut(values(settings)))
    else:
        result = planes[CLEAN.index(mode)]
    if settings.get("negative", False):
        result = c.bitwise_not(result)
    if strength < 100:
        alpha = strength / 100.0
        return c.addWeighted(make_base(), 1 - alpha, result, alpha, 0.0)
    return result.copy()


# Three networks trained for the Lab preview. Compressed ONNX, opset 13.
_ONNX = (
    b"eNrEvAk4VV3/Pm6e5ykZIkWRcE6DOPuzUqkkGjRKEZKUoYzNhpApIZWKKDI0kQZy1mdTSJOhSLMizSglNP+973O97zP1DL//"
    b"e13fx7n2Pufsde+91r73Z637c691HRLiSuJrNwT6+buv0hDlmow3MbO8uVdYqlZQSsgzWErZ1yMwwMTMxHVgMzMJ8fDyXBUo"
    b"pfirg25ergFKQ01/Ombqaur6r/2/Skyn+PkGu/gFBa4NCnQx01D/I4ieyL/2RkpSkiu8vF0Dvfx8A6wErQSzBMWNZKREPf39"
    b"gtaqD3wTMlKVklnj4e/r4e0SsMp1rYeVsJXwv0CKUiJrXVf8+5z/nKcgJR4Q6O+1wuM/V5KKFpT66zYqGfwewjG183Bds8HB"
    b"wzvo53vR/lOcnuR/PxrJS4m6eq9d5apae/06ZAkKSnULSv3NWn5BPudH5HN+SD7H9N8lf0b+LyH/CPk/bOOvyf8J8tfk/w73"
    b"/0T+H9fyX/LdfxT57j+IfHdT93/t/yzyfwv5Pyf/D9v4M/k/Q/6c/B/i/jb5f17LL8jn/Ih8zg/J55i6/1nk/xbyj5D/wzb+"
    b"mvyfIH9N/u9wf0p+62/I/+NafsEz9z/Uy//i0L+J1/zltbi/oVzp94X/J2TP+Ldk/VnTlFT+UzgvyO3nBkv/4qie8MDu1/LH"
    b"+ZH8cX4gf5y/lj/OPy1/nL+WP87flD/O/yR/nL8nf5wfyR/nB/LH+Wv54/zT8sf5a/nj/E354/z/kL+G35D/x7Uoaf0HNynY"
    b"w9/V02OOn5/3z21Q/kGpnvQvvgywIOnu4eXt4uO3wkNd4F8MqkspuvsF+Qa6ePm6ewet8HAZIO7H3ApZCf2SW4GfXr/h9ieQ"
    b"1HNBqT9t6n+jyO1HXdjtB13YzXTgqKnbn3Xh30L+z6PoD9v4cxT9DPnzKPoh7m934T+v5Rfkc35EPueH5HNM3f6sC/8W8o+Q"
    b"/8M2/pr8nyB/Tf7vcP9P5P9xLb8gn/sj8rk/JJ9r+u+SPyP/l5B/hPwftvHX5P8E+Wvyf4f7U/KdlAb/5+SBugMCXQdGs/9e"
    b"V+G3RXoS//lkpCclGuzqHeRhpCYhoiBoqyAgEDbxp21gYBvYsgRFpDp/82T/+BakBKT+uB1Kg/5T5OAR4LXR4+cGyv26QE/s"
    b"p3cjU6kh7n5+/iu8fF0DPVwC/V19A1b6+fv8+2n+e/zWk1rl6r3SZa3Xeg/vLEFho0FSsu5Bbl7uLu5+HitXuriqDtxB+QA/"
    b"/3qa/8aLeXv5erj6/wurLiXzr48eAYE/XUp0pfdAXQMlUqF/V4uk/uiOfr7VARbcXQN/cKs/FeiJ/fRuJC0l4rreK+DfISnV"
    b"Jij1Rxf4b99x/5FquP9ANf7S/XH+affH+Wv3x/mb7o/zP7k/zt9zf5wfuT/OD9wf56/dH+efdn+cv3Z/nL/p/jj/k/vj/D33"
    b"x/m9++P8zv1x/sz9cf5R98f5M/fH+aH74/yB++P+yP1xf+D+uH/t/rj/tPvj/rX74/5N98f9n9wf9++5P+6P3B/3B+6P+9fu"
    b"j/tPuz/uX7s/7t90f9z/afKT+/cmP7k/kj/uD+SP+9fyx/2n5Y/71/LH/Zvyx/2f5I/79+SP+yP54/5A/rh/LX/cf1r+uH8t"
    b"f9y/KX/c/0n+uH9P/ri/lz/u7+SP+2fyx/2/lj8/qR/ObUr9UPOk/uwWlMQG0vUg70AN8T9Ln5WkfFy9fF08/V3XrjK6KCQh"
    b"ISEoISwhrCA4+UdrhrZZQkE3r4HHji+g/UyVzX8uTdJOdLEaLaksc1kKrRJ6SiSfKcOt9d+Arkpn1PrlyNhJlzCyfza5IaKA"
    b"dWkFONfehH00owiPRnXD12Pu7DC5pazgI2Vy/eh2qPh4AG1rjcmEZUHA1zbBxpJs6uN9jq5I6+KH9l/CgJfibJ2mMdn34AO+"
    b"6+ghOomHyXu9bcy0zAJ2Rvk2tlL5FBRajiaLC2xY1fnRbM+L5UTQr4PWcR/AKG1LYp4UDf4zjNFtXxyZNsOXXuuaytozPiTI"
    b"w45Etsqx0YdOoIpR6vmV2jFspbE+lfPIoW8+mrHrVg9lraKVLaMPJMHJbhs2KPQYTJmRTfLPibKTDpbCidiv2L+wCntXFlka"
    b"WUhIDLD3+8VVW926ib5w/rDIxKFae8kFva1oLJgN/R0HMLTJnMx7oD/R6LCSxL/+fsv/z+OHbZiSOvc8VIzthB31HKC39AEO"
    b"aoFonhER0xJkOfvi8fiE29Az8jqETapluN5NwHgWIvezGRGvfMpYCjCkMHEMkehcw0QbuODgkzm8sQfeMW6+fDq3SwvrE2N4"
    b"X0wKsdl0MxWgF6HKo5fue/MWxEdpw5Abp+GJfSYMVXDHZoEeelsgjiaLr2Dfu7fS5bHb8WR9KHxKz8OL/cbQuKEPOtJPYW9G"
    b"FHitiYBDj0aAvt48SJTIg2u3x4HhAksmbXIkXPGTYpWleOT7F2VwOWyLuifz8PLkNNz1bgY+f3gXl7wYyi7IaYVVbRpk+c0Y"
    b"vhtUw6RyDlmti/QEzgIN/37kO2qQuzbtEN8qxZS5AqnOtmZXx2xnL+ieRhqcQXsO6UDDmRMY4JpDU8IvWCQGOOD+1bY0WG0N"
    b"xHgdhJ3OKXBygyYxmV8DdeoSZGlVFUjm58MChXhIiR+F0549hnNX6/GMrBp+Vg1krIdpoqmlG9TrhzOj6oSIuNEEuHhhMJzD"
    b"TLzVugVMs5LoPCkZ9shELpOcasCeXrCZfXLbl510TJY9lOLBKhpb4daR09mOJT54LWAnxszroRazpIjeF1mS+fU6tNZIkmtl"
    b"V2GsihkWnHvNu7jkPM+kpwU1CprAep8G2z4rjeciosBOOulHj2WugDkr9xC9T7OJ96cx5MA8FvezAmzMlg40kz6Ewl++opXt"
    b"Z0z0jcUa1gHZNa/p8oQ6hpt7F3mTUmFe0UMM6/zI35neBHYbz8HlfXPwpfks2Lz+Gwr19NJPc9/CwY9TCL0SR7eK98G0V9KE"
    b"O3MsMZOJhGsvR+CO0i1QcdIRT9kcglM+/cxDfQkSEFKF4LuBt6/3HPgK6JCoYFvcMC2M/7XPF/31IuCO73y4aZXI9JiHY2JH"
    b"BUZdugEH9xqCtZkWTR66CK7lv2QyD4qSGT4qkL5DijRHHYbPR+9BfXc8zOHJwrsdNrA/a6OlamsUjpSyYNKOhkPGdjlMH62M"
    b"5eHyPMnB9qj7DmGpjy00XfDD8HfRuGuBOG5VuIf7tUPhyclW2trWDOmd55hxy2pA5FMIv+eSFJv7fg+u7R1H+tbfhTu1Rryl"
    b"ZVNQu2Y6HOhVxIxJ3mhndwv81+iRkDcWuOBCBEzUuQ3crCfQ4StLWH17ItfcBa2rnOi5sQeZYdPj4Kv9Q7Rsj8GxpWasZasm"
    b"azaoDY93LsT7yk347uM17FZfx65Pv465nDoaZb8UwiZ8x9kvBHkmAjmQu+oRnleawqj4PGcsN62lT6uv450bk7Hl5DTMWfoK"
    b"wj68xsulSeDXy4eFcd10QqwY0rl3IczdHg4uMMRVJtnQ7Ak8oew7mF09B7K2TMFXbC/tmXcE2zOUYMPdnfTO1HIIUxHDOFtv"
    b"MN42jGh7q0P4dy3SX+PPrHhayY9uuAAmhkn8ZE9FItbJw7hTgSA/fS6WCT3HXTqloK5UD07R24DRFyfN5YuZzZ8iLYQYR5x0"
    b"QhAvZDyCtG06JKB2P3bkVgAvNY2/dOJlcF5ShAFD9UhV1kiY8OA+8H2tUFZtI3blpDEd10YR3RphsnFdNXB8rJnaezdg6v7v"
    b"+OaALJttZgdgWcPYUQ9YZ6hMdBylye6slxCz8QGM9h/GzPFoYCaKvGd6xxfjhKZOEM5QYOSu7qAXjM6Cc89ceKunCdqnG+mB"
    b"sqH47fsX/uMWynt04RyIda/HV21H4azJcXQTvwib65/DTC9nZume73RzVxWMt1QmK6dHwswdX2kL855+zbwIj1ZJk1PtymTw"
    b"pks4ahbg+VfxjJHCILJjxDu6787rsofr5lOs/8bUhC4FqW5DEq6wFK7XDwbDixlAnxrBEWKBF31nwuT7I2FubB3KC+xF3koe"
    b"OWUZjVqOfN5eX0UUt0vAvH0T4fasQ1BSF4UrmP2w1N0MRkbJofbjRUQzeTFv0ak9sKy5Gf1MUmHLUDd0e2hGZs2WB9PVB8HJ"
    b"WRvkHp/l3QoLgxkWKXDFKwTME7YyScEGsH+YOQZ76sNn0XiIvy4OOZ5H6J418XTXLiMwWPyCGcQbQZRnn4VN8BrEa87TYfbL"
    b"8Yb3TTj6TAu37EZ66YU8WzNXAM5uD+et/9yAn8ZZwsT3BqT6aADWq4uTjcHBzJ5ri7BJZA3k6h9mPu9JpL4jBMmcV3PRTE+M"
    b"yNxMKmtbvoOh4TMx7uh0PDdNDtxUG6AnaTvsPeVPemkVsCG1qDwhC89tfQWuvGlEib+G2PUkM7q2b0H/pgJsKjUmyxXvgIHL"
    b"WOby+mR46PwYm6bvA94zT5j/uYeXxYmkcUKJsK9On1wWPgoiga/wwsFGJvVoM97bmclI2RaDw3QO0/r6MEgtaIQ5dKnlMLe1"
    b"Zbc8hWD97QsgvkuK8Y/YymPD7IGW1NPAw1cgKLEEnG4I4vGjohgSkQrWas/haaMupL98AjPsBXCc23e48ng2WlqfoCrLGplk"
    b"8yt0QsYG1A+VhSHTT0OjWBQG+z2DxY3FyB1bhKv6miGy7yl/2gN/knpUj2za5cZ6Zn0H6RUKQAsnUh3JIngwYjseOngAd613"
    b"IH1qyRB8KhEXc8fgmbS90NIgxa6cNQZ1e91x0oXT0JawD31brMrKLXMpI9UMt/eNpNmLEyB56lEoVP4Kmp8qwcUkDna46zEh"
    b"qy/QcZWW0FVbAQZ++mTilO04VHs2Zj6YQ4KN5pK+Bh1+bHQd6L3kkrXDjEtmrT4DtudrGLmGQvBN2gSeK5WJqtJYmDl3CGpI"
    b"bIPY1h3woHwdaqEIu3tPGKhbN4NXwCxLhQXNYNeui8++bYUh67soZ1ASOHWX09Bjj+CYswSpVWpH5xEJYKJ4F/NUDDBYMxfE"
    b"fOYD95o6RDyQImmlwmB5XYYcynEFqSXF+C68AH+XX3H+m18lqj5lAvo02HHLNsLHclHwCdjOl8OJGHTtO4w/bEZ+nF/90hwP"
    b"5FeFKZ1Qm9MOy6alUd6bRhDMlmep9iFQyrGjm+5Ik+TNGvhRXoCa5zzHumOrWCiPhYb66ay1phg7esJ8bJuTjYv6ldiF9TeY"
    b"knFS7IJJ/ZChVEtXLpUiu2S6cbdPBlT0+Vm++LaFPr7aAMvuLQfpwAzqc1WHjLITIjbPi3ja2Svo3VWyzOEYUXTfXwIrN3jy"
    b"dwXdpW1ucqzzeH1wteCwuq+yYNLmw9Ay+ybzdLkAGbRhL7UrtgWFnCqwER3KOicQpjIyHai9Hln+QB/jq55hakwiZVRisGDN"
    b"YrJAoBztFsuT/MHRPM2jg8nzvkbqtCMfx1aqYZrhOgy9OB+0H2ThHS0tUrWjEoJ7Dw0MwTfx1dgQZtbGxxA66QwutuiBqO/H"
    b"+EU9u8p2z+ZCyjZRwq2+ztT1iLAzTzdDr+sjZsaKmWisUUqV5bdj+bLNODf9EpOGV5j2pHgIGZUHhx5vw2y9dJDyNiMntWcT"
    b"5+3tUMpvZg6oR1PdtUd5M+Tl2dkmC/mLvheh4iWexV1VQ1waSOgt552wNkmULCvzglfJL1Dq7gUMiHBCRe0K/mT9kThzThYW"
    b"tlyHw6oLQLfvLb6t4OCEjUuZqM8syi5dCo4+Z7B4ZQpOW65E16ElFIeuw5NrmihHWYpMnzGa8O7VgsKeIgwzqIF5Y4NhaLMy"
    b"e8qkm3eqljI7ooRYzioe6N+rQ735yCtuPoSCCv6Y+MCTZz3/M6yTPw76UyUI7BZCc5e9VPU4j6dzdhCJ/VhPnelAPjMtCdyC"
    b"U+giBzF2Xsp23KwYyIaY+/A9zLisd/II9tU7MTZ40BRyyegAdI6Mp9df1jEJ85AZdXg27875Z0z6iwWoOViB/fQpDVmOEns4"
    b"24gtbi2B5+MuwsHTB5jueBZ6gMeXcNYhI8ZthpnrbuAJl2pgL37gqQh9wKoSF/6YJzrg2KZIIsfc5JUZusEo8UNgNT6C6Sva"
    b"ivZy03CuoRTz4EAN7BxXhfLdqsS23IfGXLkKsk+a0PjJRzgb3AYuPEUyZIk6yXJTY++NkGMfvjjB6795A4heOuYs34/bC6XJ"
    b"0tWCZKt1DITz3+MKg/0od4PS1yd0iHHEELylaYdOS+MgzlWZnXAyE/1vnqJTbnZg8O5O2OoaDrXPFTB61TASt1EH3O8Jkm7a"
    b"A/t8u2DMdWtef7YMiMUKExfnfP7utBGoJyjPjhhlyQR/7ACBYnvYOd2ctTefCg06k0l4Ah9kVGfwuRM+QJrxLLD1MrEU/zQT"
    b"R+bF4hhhJZB8sY023YmjZz6LkJHX1UjABEOS+NiQsWndCC7VPHB69RgLzwczPk+/QQh7HWqiivjj2j6CV+J9vD55KTND0obc"
    b"vhCEfXp7IfrsTvw+/y5zvcaUqO9ah8b8u7jF/zgEjBdgPx4Ow6seWnBo8DXYreZMB4vqwvLXdfQufxPzJciIzFlxBDr3CZCb"
    b"XDdwEo+nV/u1SYuhLW/BW32svWSMwZLaxLpiL915cyMeXX0Yn9mV8s0KuzDe3BYlrqqyXRcQE4/b4NMPQuygj410uv8weKDx"
    b"jY57uha5mlZkgmYXXWhYAvXPtoPWqGzsaAfG5fYWiHt0l9kQMRnlp5RDSbou5h+sgII6ZSzaVcqvv6YH6wKv4TbjMLCeShjJ"
    b"hnlYvOkS079kJYrFGJLV1p1I9ozA6/wOWsrZQMt7NXjL9KaiV/VIXLvZjmp88YEI1TxY1iPInl05iznX/wa4xa0gc1aenEtR"
    b"YSc83kfnGBLwfF5GV+zfhQekPpVVPI2kgl4GJHifIHnzZi1+NfYH/WwHLBUYznNcko5WZj2wKTgCxFcfwukHzzJdi1vQUf8y"
    b"3/3AXNz6PgaL7GpRWtCaVic9wqt+mVgDe6mtyFu6YsdnzB+5B7sdBtGKse2orXWQyV8SBHpb1sDbJcsg8w2HLMsTISWZY3ha"
    b"8TOhXNGbxrTmgdj3blo77yijojGYkChBggGyxNhRjii9S7VoP9zOr/cWIhsTTNg75rL00xhbdlVCEQQ3I2+Q5vmBPC4elnl6"
    b"w9A5gkR1nCdkHdCCqfajiF/HEaZ9zxOerLEYGbJ2BqjRHOoge5D66rpSuwPb6cLHkrBo1AfQuNhPl/UpQFnAOch8vhomik/E"
    b"yf6C5N23+3jEXBm+Dv6APcnqbGyKNZ7eVAcZmWlMJHmCMYW+zLnpr6BRug+ik3bSorszseL+E0haPo8mbjiFb19Qxi1Vmfed"
    b"q8x6T/YGrzH9sOHCdJT1PIgCM7nkypwiRi66HYxam1DhVRDsKZyJjTtTmU1vnzCC4/fhy1NHwO84n16uKUa1MAXMbRbiee5J"
    b"4d+rncrsnyRPblY/xRd7D0H8sSsYd30fcMfYk9GvRclwx0OM1yp/MDXMxNKiaOid+pU5HpYOGdwoNJCwAqeYZvTK7cP4igZ8"
    b"MDwcePoekPWiHqS3y5Dvi9ZjS24/ZoZ8gMX+U2hu/xHMwTzm3bx+6Dd/B+sPuKCgWTqmn1XHQvmPIPXqGdTdXgXhxmexZpY6"
    b"KXPTJB+P6RCHelNwPG8GubMv4a3dQeAh0E0vLxfiNZ81gTtyzXR1/yNmtNJyNLr0GKfM3MHUxpbjzqftOFKYgYp5gmzbu/ms"
    b"W+ktVFBvhOaGE4xy8zQ8qeQKcuH3Ua0yH67G8UFtowrpfqyI6cWVkJA8E0PmdsFnRwm8vu4casxQIT1zRpDdz0swcOotmK13"
    b"nQm00WWENbLw2hUxiDk+EVcvViOT5aNop81s9rb1LZhaqI326nchW84ZHcqFiPmKBghNeUL9rQSJUpsZPr4ognyjw1j/Upfs"
    b"fnsQTEYbspszyzD+uz4NnbsYppZOhi13vsOxY3X0zUpxEjnnKl8kW4uV77NnvFxiIf7iEFq35+lv8yv3X8xfVTQdZfz7LjG7"
    b"F40BbVNkZjlVQIr2FVDs+kzdzRXhj/KrX81fjQ97SufmlVMr7efwllBMaQmGgNY+yjGvo28nDIGHjelwsnYa2SjRDj0vF0NY"
    b"xWJw2ijC+vgPYwV0fHkm9zTYrOAw2pk7kQidUiWeuv6MyS0hMk1gM43f5gmiX+Kp9fgcBHMl1n3rQlxzIhNORk2ASbKV4BFE"
    b"aJrMODJC1B2tXXpgwqBwWl6ZDmXiDbBXrJFXc8+c0CVy7O6SzXxpmSHg3qiLa5VmlTW+UIdQchQy/Iej5/tj9KnyELappwoa"
    b"bxeh1+BiKqL/AF7U9dDt/G1wMHgNPy5fjX5fIU62vZQgnfO0SFT6Z8va4BpsTZNi95ScxSW9LyDSPBvsdCaBhvh9lE32hGXz"
    b"NmOe50jonTmYoNAWntHoZdRihyGuDDoMwoJV6ONuQDTvW2MamUi+TYjExHhPVFrfgm9ml8L842nYb/UJv5cbsdJhQXR//W4m"
    b"c4EcCXpZByOHXUGPfQb0aq8yG54zFLrHzYI1Ghdhk2w1iAhEwdor2qR5hT3yv7xiisJ6eAcGm1AN/1E4yPoML3jeC8YvJRvV"
    b"Hy6A+WJeEFPVBApZD5ltWyxh9KoSvPtlGczkdYDPWDu6n92GrMoa3GJxAnS3LMByYQGy3/QkvjtmQgyjpbGkYR3Tou6LLUt0"
    b"sUdpYAzttbU8de0e6LAtMGlOCp6sPUdVtm+Gu94HLT1lRmNeaD3NM+/jxbZcgrkqYeBU8h7eWgzC2msmpEZsBBuWpoZHZwix"
    b"UiITmGcNa/glU8TIcrNlaHhIAfU1Key05bIrZk/Ew118xuZEK6ZpVaBWwQkYbC2OK+oESL5pBU4RTIAFiw1ZR//tGNijShQk"
    b"KLrNF2UGvYyHHK4iatvcgTNOm5gT9W3w/dBMcqGAxfq2MJx25xG8Ua3iH2zWRtOX78s+x01j5FsIiZ8wmXyeIweKNc7I422A"
    b"dYvF2PunL9ND46Wxte0MjJ44DfTGJ/JE3Obg+eeK0DatDhWdO6HxzVlGbO8rENjsyYsI7oeux1voZkkRsq/sAd//wCXet09K"
    b"JFkhF6+ULuVd9clA76GK5H6HPjhkhjGpH5/D+LapkBg5mugktDJz13+HkfKSZLr4N77FiQ/YjXsw11aQrcqWRodnJ3g3JW9D"
    b"Q6k6meUjAYetcyBPuA4ORCRB5ZU7TOdpir0DsXz7eijmfc6DS1O0iZ3rbtzqwWFP7H0P6c9m4abK+ZD5UBG/7M7Bm6ZNiJa7"
    b"efdy1+Ln90fx9B0TyNv9EUKczjKlGyZCTulTWtlWDHUn3sJaN03Esc8hQT2Zmb7FgjUb04tNZ8TQYE8sfuBvK3uZPxhed9TC"
    b"6K7bYF5pirdFB+Ol0YSyhztximk+zPIVII1yU8H02Fj4vlaORNamMjl7p2JWzlCip3oTVqdGoMXwRAxZEseLU3rPPObr4CnV"
    b"WdRe5A1y14vy399aTp9NmED2GNliwcUQaI9VJ8viw2EF9EO2oy5ZkhJNeYJa2LlrOxy36KcLz3ah1GNtMq9HlP3UY0PTQpLK"
    b"7r8vg72ciyimvh9HN04gn3Of0ychL8FhVCZ+bFEnrcHhvMmB25C5nYwCGdP4z8YZso0TMqjqERn2+rpqPBiYB5FXX2FJwG2m"
    b"SdKQZI0vA3mJxdRgiy3u26JPNhbU4qYYY3Tao0FEb+6CnStlSdukYjRfVgdvU8zJ9K4d8CnjINQYTgXft/pwb1ULU3F7Pwpt"
    b"u89YT5FkI8SKoehEBch9BJDotGF3Jc9CGCRG3qEAT2WaOapo18M9wyjcU2BDbD9IECvFDtq5LpdeqEMcd98Wajc0w5yzmfTu"
    b"62pYMSEUAw9+gb23RrJr1mqjyp396DB7BuOVV01t1I4w3rv0ieGFMFhiXA76rWrsIfd6GB0+G8Yfb+HpGNXgMttwOGB9jjlG"
    b"uoCxPc80ZZzGF9e3UXFPaZA2zYbzczrA40g5U7NyC3g7J6M/j9BV4/bgvUknoCNnN/TltKPmvWpceNSfLz/tEVyqvA7DTztj"
    b"Z1EkLlySgbp8AWTSpsGSvn3YnVFBa0amUeUMLnQknAayIptult+NqnLKOPeTA/aMliUR3KHwRFkNfKr24C3rfQinDSA/pQKS"
    b"A0/D/PZS0PnSAM9GXsNnUvKQfMkFH6cNJyO0GHi5eBvaVllj16G3oLtvPyxSZcF9jBCbtPoic3iDMHkdmIHlD1IwrvwVnrsu"
    b"SxxV7jP7bsbClA4luqnqCyVOIdhKz2Cr2SioXtIOdQ/2Y62QMFCDIOrcEs6szDPF40ccqLucIZkslY/Xkm1wy7p6nKd/DFc2"
    b"LQOpSA2y0mkEs2OgvrdYAK06BG2yOLhejIOblnFprNpHEKpJwZmTNEmHuTlTV9ADkpPnMeFVU2Dru/fg8dYO89KqGcuK71Al"
    b"i8gRuoNPehAcpnuB25UHuEJlKhje30qFaBi2rl0LxzwteLevisIwvX7KjhcmO8aL4pWypXAr2RyrmzKZftv7aPNxCPmePNCP"
    b"Sm7jfOkScNDfBG0T1PDL5ClwNiIV7w29CVXrJajflndlaz10wXMzh31Om3BZogjRfirNzHJfiKHce6BxpBDehCF0f50LG4x3"
    b"4jAzEZJnegR8FqzkNzwxYHe4qZKU2E2Wkyz7UfKJEZM+6ANe2V4C05e3g52QIz0mqk4qzm6jVSFW5EGeIcraNVKP9BAIU9Ck"
    b"C81s2UZuL9x7bg1HcwfzDUIHoc81AxjuLUC0fbPpG8FEZuz+MAjekAL3X3lhdNlBTJefAwsFttB5FXdwTPUxSOYMIe/qBVmb"
    b"oXUDz/wz2OwVxL3jqpjZhS5U3X0Y2XAwGX1OvgCRXWYQo3aLubBVgvh+8Yfho4uogJ0Y+zTwFH7I9KZb70bi+v58COEn/D6/"
    b"+nn+antVCh3ffhTPHbrCfLUbRoKsPzGPuj8y5p/kSMrkTDCqEJIQ/G9+9fvf99hmCVVkBvI2zSqiWgO9OEn6MqPRK8p2LzuI"
    b"edn30WxaAhhkjiTD900GkSRFsr9PBe/ZnoFP8e1YHdPF89dbiRuc1WHD65H86DvyhMw4jkbVo5muMEnCz1di/QexwN1jiAaT"
    b"+xi3wgs4tVGYTeqbAk/OSJIP47LwfK4U63vsG/URuoS9RnVwLPkByKWk4LToC2j3QJ9JPHcGitkqRmrxbYx3WwBKVookxGMf"
    b"ip8YDDryyszmmUmwzAWwyWEF0xonzy7q7aNP7qWBw/tb8PizNm+vgTabd3sSOKcWwzn2mSV/6mk8tfkGymSVwerxhThsTiWz"
    b"660XHZGjSKJk7+J01WycyH8I66ZKYnEaD799GAVGmhKCA9z99odQtiJpuf7wo/Vvzm/Xv7dElcHpvXXw/aQ0a+spQSJXPGUP"
    b"94Sz83hRGLmrh8aNvclUPJIhFdzTdG5yD5Qv/orrq7yJ93BX/lOpVJQr0GDdh1CcLz+U+LmtY6Xy4tlzZfrk9IoCOLfOBxu/"
    b"74TSFbHwyXEWJo0spLH9QjjK25R5KLQbnUKEWRkda+Kw6DXK33xN5LUyyOwJu3B/VBzbcWAC+8mtjY6W2AArY7zY+sF+rHK4"
    b"Nxl9ZDrcB0ky1nYf2dI+D6TGzcBZ7xaTwKcfMa/JmI1enkLOfhtFvp4yYdvW6aHn52qeS4kZu3XpXaa5MZUZ8t2aDU24ipVJ"
    b"zbxn9nfg1MmprJj9F4g+tZ94tb/HGFF7MBwuyc4QeYc682Lor+Kb86v179NxreAUJzURh9iR4pNf8WxxGHk0LZ2KG9+FvAKl"
    b"H65/c367/v2yworWFsqR2rvn6IuVHyCv/ibvvo006Szj495nsmCXySFL9NTJUUsZvEq5RCF3Glv8TJtc9TjLD/B1JMZT1YmO"
    b"0x5cXLsbZWd08hyCTFFH5wFPuUMIeUVjmHPOERCuJUmvewrA7FQ5XBcmTc5cOA6FEcLE6vIVZqbhOQyOq6GzjPbT82Ex+FU+"
    b"j86yTMChS9YwRw4morEv4UvND4C+uERGXNINxi1JhSMNw0BkmhpMMBElk4xioOz7eLgxTwiit+jRavYb3DyRY+Gb1URL3h6h"
    b"q7TkScpYYbblTSQeadzI6C9RKvOt7QOtx33wxHg3I/vFjnhoC7FLpozDDscXVHx7D3N7DA/239MgO/PNyM72AT9zsZS+nfyR"
    b"t2qUIEmO+gzbt4qxtqtFSfixdrrPZRk+CrkNLlNuUNEwGyKzcCuEW2mSFWODqfq+RrTs3wzPY57DjJghcCTFCHu2tECxQAFz"
    b"J/EBldVPgcKx70Er+Rp0cZ3hm4IF2taXMPvMQunD7CJ8wOWSruzd4HpFDfK2NwHdtR+aZTOo75bbtHSmLfXWsYOvCYPJmiUh"
    b"mL2pxfJolQC5Kf4cpmR9BtdMF/5K5zXQnx4BuQeTIPp+HZaKSdGoqpW4YI4Cdr5dAzaDAxA2pUEoMwGz1r2ER2ofgKnJo9Nv"
    b"9cGQz/54LCIOCmV2M0S2mcY+6oDYvLXQecsJITQfAw3f48PgYkbd3AxntWeXdccMwi+V0qz+jhvUaqsQc0CdQxLCqWXKJjum"
    b"KPk5ip7fzjJGDkQlxZ6ojEmFex6R9OBBIKdvjyT3jg0nC5I98OKgTOaezRjmvm4fWFz9SEtvbGNmv6I4dlzOgN9KgpvDFpFl"
    b"b+v5p0aIwp0N21BlWTz4+GbAgaunacMXU9g5PxyPelfAJA85YnGnBJsVJkHwlPdYpF4FfudvDIxqF6FjWCyMTJUhg6vFmAfc"
    b"NUxzoQ4I2k/nVaAebm0eSzevGArBy1XgpederHivzdc6WUD7dVIh8NVGy4xF9+mDafuYUVeD0GnIWaxWioZxHacYftsY9Fno"
    b"RvWLiiHwkCFeP1WCN5cKMrnL2sFjrSuc+TCBsT1yinInRzOCccexJ/QlhigNh/AFi5nV45TZJnV3HMWVJ9sGS5JJyycTTxsL"
    b"oq4pRhpbAedy8qDv4kQiV7wQXZdw8f1QFmdwBNn0gBv4zNkd1rg5YJe3E/KOvMIGwXCQTz8AbofXEVnLSnzlJE6cj34HM6PL"
    b"uKg+n/HPmIzHDYRA6s4OHLnxCHDPD0KFplhIuaHKPr0iB50JxdQjcRc6XBXCNWovYbxCBaxbooZ8W3tyzkUROsILUcdxL1xb"
    b"20Kd53VBV8obpszOiQmeMIYZ8qwSDmcJs1G5ZyAvkJA5lVv5seqK5Jh2FOrxJzNT/LIhVHcp0zN0MsS8+kiDaRQM2rUJd2Y3"
    b"4cPdd8HTLJNxsKJMlYUZDJIjjN2XYtpfOBS9KoqpVyULx8pPMzz2Ik7Uy6D+YWlAI7/SbxmrUTrpMuyzaYZVocP4KZ1F9Noj"
    b"PqrJhWHdsibYNvcYOCyMgCdj+Xh51GKwf5QGOvU7oPeUOEwW0ISH7/3K9rbcYcrOJ8JUyz66Z3cj9dWfTE9+MEUV61bGaqcu"
    b"K6BnDSpKkmxyQi52WVXB+DwPkCoRIkI12rTxnCte/MrAlaP5cGu+CDG/PBfTng2CDR8SsGXNRSi4uw4m+GjDLVYODLK74VuU"
    b"EpiajoPPaquYpBEKPG2fo/z6viTgHfSgc9QF2VaBw5ibaIFp6g8h1t4MjVftR7v2EjjVNpQUZfFg7IonsObNTR55KI6r3DJh"
    b"scRq0D5nxNZl3obdcsKsY4wTDhsixm5lNckDz1Fo01wCxztScI/sXvruUjmtexPHLHbL4IeIypODOj28gzqfmJzPXKJ4aQie"
    b"a/KGdSc6aRTbBxG3wsD1uQHR1FrA+G8yJhWmIiRBKwgCtToBNUeQBddzodVIiLzjfoKU9jxUiFaBlsp7oD81gXl3ogJvnt+H"
    b"xhTp8uT5ECaqBd7nn1CnLlGS7CwAj5vaeGe7DgI7LI5pOpjAnzfFkdkslQyTt6vB1eEzIbVahBAqTAQfbGfepH4DQUeCuxT2"
    b"MV4T3jCc+aMBv/ZSWvwVJHfJgvp+K2Ykq85su0z4h891M81P7EHXQQYigktg+5iReMxflqzt1CH+jlZspqE6ys53hcdjJpH9"
    b"a6cSy2gBdDSrAM0H66FLxZJIzC2HQk43c/LRYWanZRyu6fUEs6oPYBGQDYkZtUx23WAyXkKLWGnKkinzj6HiohQY/TKCDhkI"
    b"gJj5uTBRdBptUJWHUUX3YRM9DLOin9CHa21g1FcZstp6Kkw67o32+4NovpQV7JlymlG5ZwcHaqLwWpUHDPYPB7XVpyF2rBT4"
    b"JAoT6cWKzBnRBnCUreOPcp2DVwY8jEaRMK4sH8H6N0gxb94sgps5Kti1IQKe9qeh5G5fvPfiHNT2nsSpTRNIi0Y5iJvx8WW9"
    b"Hlk6WA3LzJbizHltMGiR6UCMqkBCyF7IrtRCs3vZeMZgKCyfqkuWsY5gmvCd6vq/oC4bRHCT+ydQ9pbHYsV60DrGR7ft+TRV"
    b"whTuFfbB95kasOlhGpPkeBaWHlUgqjLNfJvCQnqc04O6PnoQPPgdZkR7Y9Azc+LwrgIG90XSKd8PnXedpc5f+iWL7m2tBa9R"
    b"oyD7ZiWsbH9safPxMuhti4NOGVW+2+J62LZsI3Dcd2B6aTy+zhAkcZueQZ9qOPY8NIaehk24ZZgIFdgQhiGrT4DAImNm9bAE"
    b"FA6uYa5HfcKd5A39JncRn0YyaLcoEHp942GVjguJj94In6Rn87N8U7CbqjP+2xbDNqlb+Lv86mf/4PAtjt5cdIr/YGU+47uj"
    b"Gh5rP8OJhVb0WehF2Lh4JDE6PFxC4Xf5lduv1r+HVyVeBUPR7dB02oK5H7geHm92onuumzO9eol4eqQ1bIocBGdXCJGHxj54"
    b"1S8SFaM/M8Gjm/C6jSveLS2hilYH8WPGDvRX1KWb6QrGM/42+JyNtQxxbqPvDvSh4a4J/GkTM8vGvBVATvx6+CJyrSzbPhOF"
    b"S+7BsCvj4JunCpalTsOZKQH4/W4rPmrq54/dG01fHzVgJ29TZF1naTJru7VYr8HWqJQRxXuuuxBtvwZDV+lk3JqWwTjM0OIf"
    b"e/YeC1pfoKDHZJganQ+WDWoIZSG4Im4IKjnMKHt5/jC0a5dRydAA2Lu4gL6eUg1PJFSg65QUm39NklUjkpg4/x61qa/GrqoY"
    b"0OUFAK87DWJk9+Pw6jXo7qVBLyvtxnOCu0F1qjROr3JlLnkuQtP+LWAifAQTSQ2GxrngWkORsoDuItR5IMYK7vKhWS9s8cDN"
    b"QFB820ZthUUg93wfM2huOC5dXMd4DIxh098MeNu2XYAvl4GpoDBGPKvgDZXl4aNb/nAgNhh7XjoxEHeJ3s2xBHWzJijbKUno"
    b"JDFS+ECW+XzcEdg3RyEw2R5K3GxgusNo8NPkkWb/u3Dz2F3Ujn3IGHR2Ma4FmuxQoQTIyt6LbR8TMdchjyZV+8BQvZvYtdwW"
    b"H5a/geYhbbBeWwhmfgjDtivXQf3zNDgUfBudJoYzfhkR50dpqbL81kvU5owKayopBPVGxhjaGofS0tXUUCISVqzMZaKCqxlD"
    b"tRtYalvDxJ0zwoCXLSD6MJc/7/0efu2kWBDRSoW29BfYse8sprqIsp22+0FRxgVzQrei7O23+GVqOdx9nw4jHTrp0ouO4Fhm"
    b"jQ9Xv8M147fxS00KMHhQNY7bl4lNLhm46dpdbI2eyXzL04cxmjsxfJ84GbLFitGKOQOpTe1MjNk6vHZ6LwzSuwAsRtBv+fuY"
    b"rvEHIEuHDwmufujYcQUm7Cxgsq1DQKUqDRf01PJely2HwlI+jFE+jkdiC+DVgXRcErMettpexmK/LcB/1s0oPdKEwR/PwYOJ"
    b"b9FhajeKXOXhfukDcMhyB35athxzMAnKk7eCfE8QvH4fhpBXil9DpqJz8054/yABtzeX45z6UTjRQQi1ZnNxzqManu6tFGye"
    b"fZ/pjDzBc5/0FGL66mDokXaM8N8Iabnz6e3LSWi4V5TV/yzDZJ6/zFi0fkcLscd0c8gsbG9Ipd1PxIm1RQxkcJ/iR2cRtkg6"
    b"EWWVn2O4dAkolGmzb8Jr2K0BDiRN8QU+GlvJjtsaxbioj8a1HsVsePJzeG7TDSpzVrK7ZvBAbnkwxHYge3z0ERqukw86qt4Q"
    b"v8GGWLwzRXtwgDhjOWj2uIPaJX6gEivBxm85wqzqa8YNNd+hP2o4CTvngTOSi3i+urZEdEM+E1p4nz4dtxV45i8h850QOvjI"
    b"g9Xr41DXqMlafBYgw/WciHfoNagepQozxZN5T8aMJpcCO2CbbT1PtCsUcgNliLP5Y5qg1E43GiSgUMRC8Nq+H9W+KTGMcTK8"
    b"nl6JMpwOXr2WOoY/UoYWzm543EPp+qQqfKU1HaZ/YfHR6SyQeyYMD52E2ePeTjToeQu4XCuCHU5jWEMpEzRS0IDPLmJoWsaw"
    b"DbUfLZ3322Ltk1T267n7OHH0DRynv4PdJjKB/WDryy7S1WZTvsWw/qaW7NBKcfbMx1q6s06GjdMQYEr9cmlG534sz68Cx2Gm"
    b"xG3yadRaPRcPv5zCiGTtgokdymAwUpRt3qDOeE+sHsglj9HDtyJR6sl0bDlYiRWpsmToCXmy+GQcwstX8NBjN7UbtoS2J51E"
    b"WKePiVIirNDCy+it8RjjOmXYmtQKDPDQxKDTlvSYmw3jaekPw5+rYsqbnTAqSprdfqeF9/16BLoqv0NfHRHk8tuwBo1RJvsV"
    b"M1z6MEqqKcOh4koYrGEECy+MB1UjE6K/1AGXdy2jZ3kNmPVpPHN2hAgpEIiFLXpWJE1jIlnjdIYurJZmZZouMdHXNNjCt8Ks"
    b"cOVDnLvAF7TuGbAP3/biuyw9JuFbM2yzNCNH/UphWODAeUkWxEtwx4DuSsDIryfhkdkovpP8Pro7qZdmLr2IjqoRvATBS/hI"
    b"9gGkPpyB7Q/a6MXqUhhZo0iG61tR6dmf4U14Jr4dfBc/WqqzDY8N2OAsW3bBiyxGSyocm/hXUGSJLfKY46Clf4iZp/8BhaoL"
    b"aeKGe2Csb41d0hZMcYUESR7Io9UdTLH8CR+ULn4BjTvJjHCJBlt+yBqKbwriG2ULuD8viO5WsGBeN7qg86KFGBgfBbZ6uXRX"
    b"jzsdaaAHp2euxqi1CbhtB4vSZ5byQkSPwtU33nB+oQR7STYWpiePRDPzYt6UWQpk+kgu2b54BkT5SJCv3RIoYv8QvhbvhYje"
    b"PFiyYzllW+SZl1PXoi2VZHZvE8aQnZpYoNbBnO6moJJXDQbvO84PGjYGNerqICu/yJIdJ4GHjjWC7dlOEHNOAIUZ83F7axSz"
    b"fG4GnaP6FbwU3kCMdRevxMMNSxXugFzVTqg6L0J0IvxB6VA41Dz0Qq+z75jjDzXY15+yYZOXCFbUe/IevJXBPEdFfHKrHJfY"
    b"RoCN/TtaMF4Hx1aqkNlvx+LVx8l4QZHl9wdXgV5KLc3ipeGxG3XM/WWJqDW/B3LjCsB0dAJEOmiyCmNraWtiOj6sHg7EwAWz"
    b"rW2pr9QySI1ohRvcM/iqjc88+yLOOoc0YK/zdRQNTMBxJtGoqyJHUt0YGGSyAeOj7PB61XOcMiwD7oaLsx9PfIL0aRrQ2HMY"
    b"c+zlCHeRCpzZUYzuBp0o+HgdgIwd01ESjofqB7PD1qfyS0b30h5zS6zafAUivnJQqPkkXHupwxtzIRXLxNroqBPj4OL4ofjk"
    b"4zu8s6WKcZ/6gHEg6Uyu6m2as3CgH80JgR1hzUhNUvldqytpXuwz5JqsBkeZFFzIEyTOh0ZAobI3zDMfx5zTGw8r726GBadm"
    b"8WT2dcALDX9mztpMDEptRinLWzDOohsX7bqBR09Nhpsr62F80iUwfeVC8l27se5jGRTJSsOMtcNYtRXTWPslHCy8IkKc9tTD"
    b"Et1GmNwYSU2/d0Pq5GB0n6sBVpzhbF+/BoTKLcTgq4NxuuRJuPlWic0pGAtOzlfAfHk0rguPp3y4z0+Y3ABjl5ji4AAn3lKt"
    b"Xtx1Mxoylu7AnDGL8eB2Pdi6GlB9iwdPVesrDZ09GJslZInDVwqbVsUDc/KUZcSzYBxnkY0pF0XYuRsLmUGj00H35HjIf+KG"
    b"HQV1MOLTAjQ3iGGmDBMhurmydOahEpSLe17WP+IQfbtqF3J27AQJmcHUO+kzqK95jTkHFNnCklSMNvjESIWO54X3xuDUV3fR"
    b"JSGf6q8JwE2CT8CyiDK7nzXgm6PFeHXZebxqLwdKFoRq3xIgR+YN9KHVsXBeYNYA1yloOngyDtrylhEJqmG6h9TSrpAdIKiQ"
    b"A/4+FnikaiWzR+cOb0EiAxu7nCBd9yJsF3LEtyIFoAJLQVxUGF/qa7Dnr4nj6QQDeGTjhmbzz8DptQ9xpPZuMHqtixdv36Y7"
    b"DC/j1jeBmPa9CiavrKRMoA2oq/SCmuUQdstIF1xl2svUfnmD+Q7j2M0fMxG4hzF09ICnnfMYEj8gTNbJs9jm/AnsehwxanMx"
    b"mjr1oQZ/BFtRMBodwvKYaZ9rMPHyMHTe7Qn9eytx44gMPH5zPB7YaQ9+7z+Awr1uyBvRBJ3qlgPjpwhoiybjg22+bMzlTHbn"
    b"xZVk295D9MBtGbZ7dDRR97dh3BYfA86V7WUqC4/AFHIDDNXmkAl7hxHjOVrg0VBOHo0xIbGy95iXaz2JtbURsS/+BMuOF8AH"
    b"6UsDnt4EJVZIsjEljmxjkAle0ZAByejXcOPIAv4H8Sa+pmUVRN5Wonuis0Ay4AQjZfwIHgxWhFkCSqRN357JWSYDw0dvone8"
    b"OyA+MozGKCuiI7FlKrXl8fHjZ3DqrQK8VjOGl9kHIHd0DvSz7bDV6zIUymaDrusGmCPTj0GyImyywCossM3CwiPnmYxRVdRK"
    b"fSfMSxMlV/rfUEX75/Bs0mU469bEtOm6wOu28zht1z5myGoT9ljadjSU0SH68y6hZNRrbBPWItdDF6NrrgnuWbIJ9ep98dPy"
    b"EexXhQvM8pMawG0+jztbY5g8K3cYbGOJvJnyA35ckN2zIJZxLjgKMvME0SVFES4ujUA3r+lss8sN3JSuzu45qMaeObwQBY5X"
    b"wbLDEmS3nxCZaDgILDumI39MN82oK8DIg1mQGVYKitjAs9vkAAsuFoCNdzpSH4oOL++B0q5Zlj5bP1GdLXNx72p5/OK9nwpy"
    b"P+PdA0A/G6fi8QN6sPRDFZ19oAu6bEuxDx5B3l4vOLhBAjU0sqCUJ0TmYC+uv26L+uetISNaGkvlXuFhhxZmpdl8dma3Hc12"
    b"OoXtAgK4IFYQUVmYb7NNEOK+n8BTgtHQnH8WwydFgs5uKdaZXsNHr/ioY5vEZAgLsnX3RVmNAFF2XKAu20pFMfqbErt8jTD7"
    b"uDqO4dos5RtPf4+ak+OwO/ksWH7SZXd/T0ND6ZcQJ8TF7JXn4Nmh6Xi5NYt3JvYbGDnMA+t5XNoXl0SNDBn08Q+Ez/eO4HfO"
    b"MAxMeoRyNzZDHaHMHb0Y5vO8x5i/6Sq6l0qCpOpwKLMKoP6Rm6Ds62L86FoLpsOPMLHNJmhpXo2G1gqsUG0C9igtoY4v8lE4"
    b"fwqUX6zA8WAAE0QO4JT01/R+oxg7OnkPPik4iopeNSheeQS8ehUZv9AUOLv2DI7O3wMlVm2QN78Ra7hv0KH7lWXA4hn4SCQV"
    b"rr1PYtYKSLCCpyXhnn02r037BFyepUxyX1cxDpqaVMfEBGdPLGLc8pTYTdlPIETWgGwTkmbFHIXw8dt4GCS0GSZd+ALCS8/i"
    b"2Mvm9CXnIw3zm0n1u74zVVUuWKmrzh70HILTxGYBTciDK2/2YrZ9Oj5dfhoXR7eht1UwBIs/ZzYf7WZOWF9EF9n1aP9hPiRa"
    b"DoWlPmvBtywLWp2SYf6iNpw1ZxDYVz+n6zPNiaGqGmkZUc97WxCBmxd9hql8d2aJ0FQm0KgBD90cgrpNwuTJyrOYkbgTGzzb"
    b"y26Nvwc5sk+gUjoe4H4JI6hqhu3vh+CJF8K4jl/LeN2dzHjYx+HMpiQYvUuAfW2VxQh2tzKiYndhSK0JI6xhwS4ayElWtwE7"
    b"1M6GZceOgpgMGcKTFgSbQa9ArckKLA8EYFbQcWxXH49RX1bj8vVPYE+dIDvKZiIUVVbQpJyrTP4dPmO1fhXcuBM3kHcpw/fg"
    b"RvC3vwBtdpNwubAdWmpfgDE3djLWp76gi18PHOxcjO9uzMXKpW4QzI/H0OuvqHq7q8XkyIdg9TkGzbWPgGPyScbf3wq+X+nB"
    b"ptogkO14g120a2C8sGLy09xh96FevDGhn9dk9xUfvbwE3FcyZO+UNFgefIOJLxNhDyaOQYXClTDoWguzo7QKD969wDQu40PT"
    b"3OO806fnopTjMHwufw6GhOlgTIAGNjVsxUdPt8GVcQ20uncHdjSMpe6Sz+iRiBd0zKuBMVNWiNxY6Ak7PnrgNc8o8DLVY7s+"
    b"C7P8ju0YWPgYvWpmsC/Gy2Dr7jz8VvKEeZ7RzOSeUUbvC6+A7TPjt3JaaLYDh3nw/RE/RrAHlfittObKa75Njyfo55Xh+GFX"
    b"oPtiKDjbCbFH/O/DDMMtMMn8ES0/fR5MhxzA/BEuYLpvKK4zSQZe3UBOIieNh+elgpGjhMIv5pd+/tdqtlaK5wbB2zU1cL3g"
    b"JL53ZdGxl4Op10fg6vR3UNrYjClF7+jM4h6MmdLCP534DuB0DfVtUYWPITehfkEuGB22kVAYeP12/umX63s2j554027zl/SD"
    b"yyD+/gIGI7ZMxKt+HLzcl4fdH97yW+WuwJ5KGYh4bwoZuroYES8LmiPOo8rUELy9Sg+fzNvFjI2UR4NdUfAq5R6dzH3Im9W3"
    b"HYioFkrtioFLAq788WKljMy1A/zW75LsQzyAOV7DCSMWSSe4vET13mjYtX81Gmx5BdfdDEhoSC3Tm2gIrGooryIgHca2nKNV"
    b"05fgohI7rGA7zG83qeKjJGvc8WkWOk+LZPzr5uAhvY904vB6nKr8glkuexMM2pVg7LcJNDb4DmrKuVPJgXGw2m85DZxRgA0t"
    b"zriNfGO6zgSgt0EJNZPLY5Lv1MAd313ofcKCamjrQ37sPWqiHENvrIqlUbMWw0PnIRDW2UkjuWaUvz8ck+VHMKtGrcKRb31o"
    b"/Bce5JT3MhYthVRSURs21Ogh3etFhTPG45ziCOSFpcO88EG4OjKyjLeonuG6joQQoUwmU/HjQP6iBGLUGmRJNnamR0NUbigu"
    b"3T0C+u/Z0Ld7G/DlyLv47LMdVg2dhDcktKhIegk/Q2Avzl+VhlZ1e0B0/xq8cEAcT6yKwDa9FTQoLRpuBOUyRveXg1MuQs7g"
    b"ZyA4OAgsdl6ytHl6iVk5rYV/LWMjeu15x5/uTWlo1hwctysWRT2FSdw5YageLcSOHFlKqx6q0H3rhWF90XmssS5gRuZKQHh5"
    b"KXoExeFOkUW0aJAI7qMjsEGygu7ZiDA8sRIY1gyCpW8w8gVlzJspAqCtOwfLO9PReNpZVJ4jS09craJaTw/jhSJpdrnQA1pQ"
    b"NZv+f3R9h1/P0fd/W9HQEiGiRQuh8b7n1VAhaUgoKpUS2aWQtJUWhXaaSkORlt73vEpKhEoaSEUKZWTP8O3z+z4ev8dv/gOv"
    b"+zivcx7Pce895/oxH7DpdjB4p4bT3yOH4IjsOcpzzA+fNtmDkg7lWHMF8NSFKJjzXgm1dDthz1U+xt1uHTyu8KPH5c+CgqYZ"
    b"xIbLscl9ZRRiLlKXn9aoRgc5TunPcbbcI9IcycVlwnMg1O8i/H5TiEtObKaOMoLMvuaLjL2eMX4eCmePd9xgHdjTbGZ6HVud"
    b"dIAd/1zFdvy6xD7ZHUEHA9NAWOosPD/zkMac3QGH6+uJ88J6lJavRs1PU3DC6hwIzZ9J8x8LsD++nuZcOF8+WfN1dN6AELVs"
    b"SCImpd4g8MYdbPcdBa2tB2DT8RHu2UxXDCSzQK4xDBfKT2FDfrhwOsc/kgIfaTSYE4UbuXXksvYtskX7GBXWj6WNjpXk1Q5D"
    b"ctm3E2PGFHHR9Ar88/jKJE72gah1LgmWmM6EfudhYFLj/fgwg/hnDaLx63802X4DDQ05M4lh18C9TZGZVvcTCr5nk9agc9wd"
    b"5DU3w06USZQ/yE1/HgHP7+SAp7MbfjRVJy8qeEF6pzBwOk7i7oEiwjOdH5aG5pCAIzFk7r1l4DT/DOdGhQKE7dkFJ0oLaZlt"
    b"HF3k3YoJeYFUvCIDdgw04TRNd1rXoQ1iyS85L4Hg9d9fyPiJr3D91FMItuLHSCrDSO+k1OqpOXG7PRP/pTiTBR5Pib9AMvol"
    b"ydBvu3I5ncLyYKVPQarKhSRJu2NQbyho/ozFX2IAPwRv0w82F0C4IwJmXY+GC6pOmJhfBW4Pc7F/PXDGPU7R4s8J+CmoC/+4"
    b"elHTR1p44NY5FDmwFfdof4CvonfBqecPRuUOcH4fiOX4i3Vj2toh8v6zKHtlfB0bO5SKbk58nCKBR9hb648nTX/SKVaX6aWl"
    b"IzTR5A138cIKTrjjDRBXUoHY9qswEGQEGj8ntZqHP5rk1OM+8wx87XMCNgyWgMZ9M/h3Nhq8r30gwRZ3oGD6EQxKt+FesbEl"
    b"yzZHguu+BNiVHo6JJRqQf9UXndpK0csokS4/kYCSOjIYtOwG/SPCR+MHh+pKjxRj+LNI0FUMpr99RaEnP4Djs/Yc58K6uTTe"
    b"exHNiXyMd241YncXH1xZs4E+e/aNm/HiFvAsOMIpf7WY1d2hxPK9O0Jkva0x70oy7PQogJdHhNiA0PkwxV55sgY5cPjIdvz5"
    b"rxms3zH0w9cyohiTACJML62+LEzGwleiyMg9YvpXHu11TuJIZyQIW+ZxXV9ZwCztDk7SlFR8d1EWK4Vc8R8jStt/xhDldmNY"
    b"kJ8EDSZ3UClvgLMnPAkYcU88/1KAVPPWoo9IHz38cg5J5k/F77WREFCwEC4/YKD5Tij8KHAmkXJOwHZcg+XvevHyi9vgGPCV"
    b"c9DUljSdf00CzuWjqskRENl4mioLnYQjfoFwbB4/CyHWKGZUSf+kbMXDyYP44vAs8tomCbeY7eSqFbDcmWv7yP1NqSDgJc/d"
    b"M3sxeeVYwvWY3k8n+CZxpDwbTXSfw2OHS9hyIoM2/X4BvBp+2MGXjD3XzRmpDcRgYKQZW+5qMisOHwFHczU2t9KSSSlOBhs7"
    b"Q6Kq5orLl7/g9Jjm42e9SU7M/QZnO1cSM+lomO+rhMVVyrQ6W5qN7/lFV7llwbHhBWwBXw/OObodvI6HYU+tKfuv7yLddCAN"
    b"VkjWEpdsF7hfIoGdf34Q8m0KznHX5JxarEEEJVlQaVMAp+2vsYibjnZZX7FJ5Ag9Ii7ILnktDI4Gc2Ge+0KQ7p0BIzIruJWK"
    b"C4BzJRqGbyK43iriHnnYTZVrY0m/SyTkud4kfCqN2Lp5FA3evcD0iMvUJiCV0zVjClZ2XCObBlLo/sICdDBfQr+U6rOXVA04"
    b"mx+J4ba2zVQhSoi49QST/V0WuONSIGz4shp8C/bQOJUWUm3JDyvSkEpqFlIpnosgMJSOAUfl8NaeXfhZh49tX5NDDeqFIetU"
    b"HQpHbIPnEsFUZNAFY/6M069LxTDfJIF+/ldN1ouKsJyGsygadh19LBupUowxnjc9DYm7bnEe/eSA6bkbEF2txRTcugI7h1i8"
    b"Yxg6KYhloL51tO7fQBJa2+/l1ot+5nRP4sXQikP0ODcUVT1PcG6qvCOJ+zYS1S5rGFJ1ID0OB/Dx7B0gcvcH8Vx3De1K8uBi"
    b"wgnytYmH8VbUAvnxCvrGL5vD764Lb4RncNtWa4CWWSt1vvWJO3NuKy5/moAvNuiA26pqctRKDAfUATgj/jChux5umDTSPzai"
    b"bJ6CL2t55xXxsS5Er3FL1mzgJJbPPsgs9usjZdk50Gi/ndk3FEath4fwl3Qhc0NgMVMgW4NhP/+CSJAejDrwgp5bJAspS9gZ"
    b"ZopYKFmKGbxjeGp+IjiJSOKm4uNwY9lPiFU6Q/cFTWVx7moS5LEFLE1XoWTtfSRG66G9dT08NLWmpy+EYM/Gx/CDe5a8VOHQ"
    b"3umKsHU8Ar9LWnIz3uVC2uo3eO+XCMPrI4srZz9BCUaRUZDPgasvWrjN0yW4sWahlBu8FJ/+C4aHuh+4jkt/Q1BZC+4RNIWV"
    b"nVvpqJQarllSDE2lYmSDaTNJu9GP05svk/uzt7B+gQ+RDL3BwJOG+Ff5E54zZHDWojYICHeHgoIwEuuZQiWs+NBRnx8fWbxA"
    b"9S5bHL2dhwrPVOiclCCc8ZSfhuoEc7V5o3DLCy6mrimiUo8sofjMb2Q//OGcfRYPqn+2w56PUjhn3BN+HlhmsHpiJeeV53ko"
    b"vjf5nw2yQNreGasDpdjC5iZQtYsEp0dVuKC5hrvVRRFGp3xEj8cJ+Cf5OVaJq4C6Sg+Wib5Ax8Iq2LclB4OFooAuEWDGnbLg"
    b"2xEtjkT6WazreUHbHf3gfJkZHJE4SBefeAoe+k1ET1aPvFaQ5IRkb4actgZ0EqtD8ncr7qtwhw+6XuBfHIFT+sTBwVOS8QtT"
    b"QJ78mbVXRoUYzwPOkHnXDqzHzsD64KE6dtlD6PMsAOfjAuycjxLMWj0+5kdvL4YG/QPB+9+hpMKH9k4gqO7cwfUvWYBrtRMw"
    b"NPkiaL+Io/OdH5Devd/pLD5faH3YjT37DVhn3mxY0d6G2y4sZIcb12LJJI+Si6HwOvwDNu7lBd7jMgi8hJP5kEu0TvhzcmQn"
    b"cebrdepcdxxPyOqir+FKvNYtQfYdmg2hbyOhUKCazDbJRA/Tk9RBfR5382c3XM8NoZsfKWFWwl1ydX818tXaUMdLoWgzdZyI"
    b"jPYSt3xjXFVfRDdpp8AlrzASjTHoYRdKz38fpf+ybqCA8BBnc8dp7vWv36FfsJR78XUEln77DleilhIUlqU/e8vIggiFunw3"
    b"fubKtUh0jnUjE0MMNZGKplV1JVhSZ43bfxXDhJMeqd6bRx2Mr2JX+Gqs6QO44XqFbDSPxuX2NWS1wiCe5YvFPo9Srox1DvnE"
    b"44KS6TyMjvIWWOdoAvqPQqAxiodzyLOErFilimmjtZjufo2eOLMPy56l4bRkZRy9+oXQ3DLUmXubnPwSQL4b5NDFAZswWPI5"
    b"Xhk9h7d8YlDrfBbycpShQDSWcCc9bqNoOCfhuyesdqnHhe5ZFN/ro82uWWTxrjPQGHMJthwPAYP2kxxarkX/Ns+ApZs6cEZ2"
    b"ClUMDEHFqC5qglMMdjQ5wr5gLyL9q54zx10Wt00h/+OM4s0uKfL54ib482Mrmbq3G1N0iqD8yqT/euvG6sxMgYnUWEbvEJd4"
    b"KW1Ht1g/Ju9+M1ekbwbTMerF9PZe4ZxZoAnH9w9AoNRK0BaZz77UeYbHjquzj5Jf0cFRQ9Z1swJueb0FhjWDYOTZLNgV2gZF"
    b"p6YzF6dehhlz/Wlqwyxay9mMt7i1MK/QwsBwrRTK8lNc5x9B/+QWYjIjy44KTwH7c+mociCV6v0aJWLSKuxntRmcXw/0MUzl"
    b"Pvpa3IRay5WM2MgQxN6egwcrd3He1/gTP9Vn3CydR7jiTS4+ujOHLb7Ui/zBwpB87ALNqG3CXbzXseStNci2amC1ijfM+WFB"
    b"ou4psdsrj7FnTcK5Fg+mcy/NUmADrBczGfufQfvJZ8RxkQNzIYWSMY0x3N23Ay5vluFOPG7ASNlaDqbFk/PplDb/s8CuwqMo"
    b"UynHTvel3ObHT2mx0m7s8a0j3wRW4wfH9bQLM8g99+tcu5CZeDonjTzW6cbv1tJ4VFeE3NNQxF+dmcgXkgEHDjfDg63xUNm/"
    b"le5/ehI2XFSFnzJibLPaExw7/Zwjj6l4v8CQrcj9TOevcMHWC9tw94Im8F1jCZcvn6WfHsZy+TabQNjHdI7up2VAB3fidcNi"
    b"wv+AJRXMZY72sCjsSN4JHRciqGauOBgFHsSXgue4OcscwOHFXlzIlBDbD4JYPrcIsspzUGX9IUzxfUesR0yJ2t0YzGzJx58B"
    b"O8lERw+tVlOBG5eVYNa1Ejok9x2j41yY1UoqTFqEMlu9yIrD1/EXgopCkU96MR1WjoPdKfyYY6IBG+fUwo/zo7B/kTqOfn2J"
    b"8Tne8OjifkZj4xoC/suRZ7oa81i7C2ev2sqeDJJgQkNP1HllnMOexpm4bu914D+7hngnsFA1UgnP45ZRYZl2Mmh+FQpjQuHB"
    b"ktWgTdTJrDQnMGopMPjHzUGuWgkqYBMqGz8mSbZ7SMXrGLpQ9RoUdhTCeKE8qB23Iuy2LFjAn4DnV3tDqogbWv5Ngsj3+vD8"
    b"njhuz3xao9e2kquaIsmWrOMDy7PlRN/lAz30vqsudmUrXdfyltDWE+TGZVv24vk1KJphxlwMeEUanr4GuCc66SPiwH72Eih0"
    b"Wo2rQm5gqL8oWT63lIu6lSj38z62FRbDG4GToFF0Cj+ujKNiAnfx/oOrJNwwCqrO9aOZWTotrBhEy7FB7g/Vcnr1sxp+bjxG"
    b"BI5q4NoyeU6ZdTAIRzeB8bxosFlZyS257QtmT7TAnSsBB5WqMN+pD424OXRWhww+vrEJrYSD0Vmsl9OtVwhx57WBmzWPk5Eh"
    b"wfj8uQ4nLiUZGMyZ5MvfXzHDaB/lvirFVOl2FLY2wlNVDG65f4D+lbbj/K2sx+4MbeJyKxTflqXjy9VP4a/7RSg7dBlzG/lQ"
    b"ymo9WeVuC7KzjfCkdxpMVKwgKwfmgW33ebglajfpu/yweekWGLNA+PpWhRQ82I3RW2ZBtPdGTiu1pz+ly6lYtBbSwEM4wlnG"
    b"ldEpgYiGXfjJptXg8BlhPC1ahLc+F3GXfw8BE8N+3Ci+CE0blrJzOxTgJd9T1CqNZe++rqXFT5No9rXDOP5egXGeXmKQY8cl"
    b"PbEz8MFAABnvjoMR1SRsP90ErSFS5Mr0CJA5/QD8vGbBxBN3OvTWkuwLnws3FFzo0laGHnhwHVsuxiF9q2HgtLccB09osRqr"
    b"3tI16x/j0zY1tlBIhrl+pQPyd2XgRdFm4jgtGlxqv4Pubk3o9k7DlL9XSB5XldtfVkhTHlbj323BmNg6hT0xrsksenYDHbr2"
    b"wKOgF3BlCFFdJwSGVrsx4T1CbO7oN1yXH4Sq6nfxUVInzpu+HIfEI3B2dxX9pRYKC+0YuJR5FdgHp6nN9Uza8b6eaH7YyxEq"
    b"b8bLi3mBNgvBTz1l7Dv1BLpmfaddnx/RmC5+RihNHpRv/YENT04zfx340dNrAp5fqCC114dx5kx+Qs3T8dl0Lj7YoYPzRJ9i"
    b"/yoLzBFIgu6pKXB/xx5yvvcaGP85Tv6aPofvsQtx209JOD00whWtPUgKJARJ0YoUEr0nGrrshHG54SbYs7kYRTdKwmOaQ5RL"
    b"nPFwbjA0hlyb5JMtYKZqjkba/njftAq3Zxnjj0B/CDmVgOm7RqnjnhR8ohyFGa8N6bkd6pzO0o/0qPkU/YYoeXjVuBMt7Djw"
    b"7tgtnOFrj8O6Mqzh6ancJa0pePrSGLZoZOLgl0cYmtCGY6980MFdCW7pXsDEbbkwdTgX1lX6Qu9AMfydOYOZN3EI7k5PASWp"
    b"BWg3UIuNqmfQZkyKXcZ9i5+NzNg1m3JRozoNfNM2IKsnANfMj8Oppnp41hcCFmZT6cfnZ/BFhTFMWaEHPUQaT+3dAHHOxRi0"
    b"qAJ6ApKxZPV9TE/fiI8hEb6/bONsOGJFZK3UOI1atnTEpxxKziwhM00N8Om7SjgfNhOHRgwwouQ4LllygfCGFKH2ASvUWD1O"
    b"Cr+9J1bXdHCd3gHIVK5Dm7TP6O/QC8Y/57LP+1ayW6LdMbxlIwQMr0KHN8NUc70yKTKOALFtq1D3hA+oTCknGePFsOpQJcx5"
    b"Wwo2H3PpY6H35PaCBWTrFAFQc0wjiY/iORuv+YP5nyx4N3yGCNYVoMtoAPK6naMChzzAeKEj5LyIp737Q8i+pGQ4I1AIbks+"
    b"cl9pxuE/3R1EXjfLoGmDBk2J+kKDjp+i3wvySUvVKdgy7yqMqkmRzfmLOZvdg/F9Tzh8N/TAv69LyFXFG/A1VhA/34jDqx6b"
    b"yTlTb9Ki5werxkKo3XJ9eGubCnZSLbDfTwht1yrhDZVZ+GbzbLiyP4IK5Scgv1kJCpRf5F50v4NDf8KIUOQh8uDBI7IFGfix"
    b"QxCz89qIjnMNqNbaYEBkCJpnS1GZigS0cK8l31yy9a1zVOGR8SuYUhLKeeglgvKdPHij2J3MvRZJI44Ukqhjq8niuvt1QRPB"
    b"5PHJjVRCrw6f3fOGCzuy4Xr0crarfpTqzhNiBaVvwRV9E3p3Wwi28e6nr2IU8MOjes7y6Vdx6XgmSr65jcu0i7GyVJWEX8jH"
    b"YjE9/C50Gr1zc7Aw6xW34dIBMJFIwOM/fKEorxx2hLijQucpTJAqhoFDTSCQngjT1/hCjFowGmYX49EVUphiIATGSmG06rcx"
    b"WG3zwCt30lBkSRau9ZeFFdlrUPcRD26q300EfKWo1cgtUjdHCVXaGXJa+juJPDpILmZNJQ1VX+viBJWxv8MDa6pf4XBLLM48"
    b"dB7pvyjutS+1mDuthio9TwSvd7EQ15tLt7y8DRssFqKyJAePxAhj5Hsj/Dp3N0TwKuKY+nxoaZxFMh/uQWubxzCSrwS2g1OJ"
    b"/489oJjrCql29sibeAod286jTz8PayQszAZuuEpEjcpxtoIz7dobghK37sI+MSmGaXjOYSLUIe+5GtzKvAGde3Xx/Mw4vPxu"
    b"H/77exBkYnTINUkT2OVhTcVXZBPrqNPY8lkTe7ZtJREhAtiy2gisg2O4adeF0X7KcpzfZg7f06Qhpn0rHk8OwhrBZ/A4p5FE"
    b"bX1CboRugR8/wvBFfz46VEWhiZI++zXfGsaLeHHn1M/oa5DIkQv8hLlDSShtno2xIknsr++ItgHh3Fsi2Siir8keuzaoL7B5"
    b"Gs17n8k9yLTBpc+rMIi1wqDFdfh4eQpmDkWTAz6zDUazGE6+uCTLa+SBjywt2RND4awFDcKyk6VoJspDD3Kr8YzKC/BbJQ+L"
    b"3MKI1M0mmFWihUx2LMyeFQ9TdRdwM9UZmGpoyLjtCYDl95Oo+IkgA4ePGvDjSwkJk4uhnfGB6HnGA6eViyA7e4Rr/H4vfswZ"
    b"B9OKVSRpriteT5wJ8+4EYfFKRFUrW1ilWcVdK3ydmjTKsQOSonTdz/ckU9oZn3vsR8++NlLcrMge+arCOWnwAi1Pt6EcvzXs"
    b"nh0O829fwpgGNXb7xlx4YRXNVsj8YZPf2bD+gofQwHo38r4zJwbHjtInbWYU8RR86RVgaeIlND3oQnPejVJZgSjUnGqLhxf2"
    b"UPvmAqw47gh+iymWL1wJSjbT8M9h3zoTo0tkqNsH2wfH6eP5smgU00USt9VT74gR5P4tQpvaKbC/zh7Ha0OJ79QHYPuLDw1f"
    b"+E16rX+wT0sPntwRZU8+1qZ/RtIgWYsfjKo3o5e5LkbfFqBn/SawW3M7XZhqCWP4DBLOWNGV1RXwdu1BjLXi0uKyF/B88CM1"
    b"dkqny3IO4R7XOAPlhzPxz7x7tPH6SXy3ZylqfKjDVHoTDdre4yqvBnT9pUCHZqmwBVna1KzaDzf68rGmKxJQhecpXRXxisar"
    b"yrF3hZTZ+0rCbOsiPrZuQzuOWaiyUirhqHXQg/m0XJsYz6qnggKLmIEzD0Cjph6SVmQQzwuVZP0+hBkB14jJHg/od6qFUpNH"
    b"7K2eeNb/gyRaaFmyMrUFbPLFApTicWItq3cjk+YLI/PnY8sxWbyznmCQsSv+sVgH/poz8ekMIeZ0oyjMcO6G4F4JiLgayMl1"
    b"SaAucUPUmM3kmnMUYFdsDpRMy+McW7sXOkgpUTA9Auah9rgweB3c4xyHNVKJcLG/FHPzMsn+r+XITRbDE8LPoFRnLpZ4D9Ff"
    b"IctxuP83bLEZIFdVpGDHsg7O50eByGMYTleVTGM2LRQw0KwMZe443ITAo26496wuiGx3YPeev0l4q/VAV1KQUX+ygwwp3iNb"
    b"vJZRs9+NdLufCizDLSDw9yHXxdccDmzvwtV314NP/Chns1MLQtxtHG8tA8eIzfA5Sgnkyh5CwO5s8Nq3C28ePYL3Ow/j+oOq"
    b"bJPafcziMURzmaf4sTkG3+gXYaXvGeKZKsQc1j1K5jQqkilfpjPZbYsZ4UwWQs5JMfFNYWSX/WWw0HoMqw5OYxOFF7MKqp04"
    b"d/QT/nWUohfbfpDw4nxcetEC6BcN7r4VB3H5lH9cL/PpEHPpKq48mo1f2x/hyju/cdEbf4jT78Cxlw1cQX5VDBYWQx9pDsS/"
    b"1cbYIX9o33AMO//NhJlx8nCi4gvZVjLIjR43pLdEHUnvio9Eya4NfAQFGO3GPyCi/wEer30Ey9R02WtGj7BKXIDcE1vMuOV3"
    b"Ql32DGZrQB/NLUzBb2FD1CxjkE7rPoTD6zJxyr5QXE/W4OWtn6isUg6R1v0KS6XiQWh8KsMvdIJu9M8HM9vvZHhgBmTdKcLV"
    b"Fz7T5YX6XKcIb/yVZwgqJX+5vKrnseDzHAy9fJrDrIqifPevo1xjCHwYjsZNw5ZYLnAbl09VZh2Gw5DPbQX8u20ORYteYvmS"
    b"cuzcfQXlW3dhmWE4Pl/3GY0n9qKGlSA8sbbEX029nANTVSDKW4rzXMOZ1JjKk4oNLSRFmYtXN85ijygKsWsE99M/87+R6bMH"
    b"Yf1aN1hLS2CbyRjZ9W0REHF+dplQOKYZhuCfo/lYM3sYc000cKzmGhWr5WG03lvh3XIz9L26kZgL+qHTuRASR3JpboIZJ36l"
    b"O5U6HkjsnkSgf/0xnFq5HVZ+MMW2befxtM1x1PnqiqIFe/CWwqSWH0G4mvYRHpeJszKnOVC9yQWLAmVZYUFRVu51DPavT6PZ"
    b"1J4TmlJroP8mBqc0riBhNdmcd89OgeGbnaAr0UCM0qZhkYsI61b7AE+pqFOzkWu0WCMZNvweAmnPJbT4pxLymXdCfm4SJ/Jd"
    b"Ln2rfoneypsHqzbtQ+ORh9RRPQVlf7ykLvuSMa7sFHy6dxEXPK5ELce74BQ7H6Ra86DkoBqcNi8mkpVpuKGwlk0OlGb7Hb7A"
    b"WKYf2y/TgjNyzZko0+WszqgVOzM+H0w6tjDrZLnXJ4K6EUxmMf4eo3iMa4ErpwjBy6JBlD4mwC6q+Izrti1gbgyGQGKYPsxM"
    b"P8Zo7XwD3N19MDIxl1Fb0Qldfj5kT9JSzqEnIfTn6w2g/EcJBB/GYnmXPopcEoLIXJa4vL8JZC3ANo+vJJ6/Fw4kycGyivPo"
    b"WdIHnSsX0sRAfvYnHw8krkNSvOMV+TYlk0yV4oLg7Fdk3FyfuF05x02QEaXdhxtoz9VL+KWnkaRcUmAXuIZy16hp07ThYtw8"
    b"+IzKrNBBxYoE9t3Jc+zez1vYgKcirPnrdzg8dpNywhFI80sYa4vhpPe8wqX1J9H5aSYxe7SM9ZgThVx2KqlU4mcH3hXQQuNI"
    b"0H8ZypF+Po9kCqmiEW8hMbaMhw8RahgsVQixTqXkjlIWzZK7h95BgnAfbsFvZz/u12O5mKF9GXKyRCD2WB64CagR+0dtkP3E"
    b"Hbvv5uMe8VPwxGI2S1vKcF8nS4zdD+G8UwtxkakojslFkKufljIW4kvooqRYeCe9iAm7dgmX6j6Bo07dEPr2IV6RvcxNS4jF"
    b"vmdH6dId10iU8yZO0O968t5DhZZs287dfNKeWI1IQOkvSTyQ7gBzYSkKCHkS/fJ1OLE2mlrc2cSxblWE0UwCqvOL4JmkPiYe"
    b"qaZp118S7ZbbIOXdRuRrZCDJcj/c3pIEFxKE0OzVFGb643245OdXosW7mhE4LMeKX33L1S65y+HEHAER6RkQqReE0avvk9rp"
    b"6+D1nnnwemErKI3ZQ0uZPwaufYf8I8/oHjk7FDdWYN2GxdlRuz5MFHZkF3rH4YyIi3ChVJmOO54lbUWlMHumHk2fXFd3RS4U"
    b"CJTCgda9oMvRQwUNLvZParwDR8Po9g9BYFBYQ138krFHOYE4CxaQHym6+MZ7MXeJEMWtOfdJflgAdJs9IFmzoyDisxST/qSS"
    b"9thshXjxDWhtlADhj2ZcN/0EaKEpixvqyzDB6z3yKD+k3rozGd7PEZght5FjVa9O4tpU2QX/LpEmjTksK+WI6ivkcGZkDZ6z"
    b"mE9Vunfii5JRUDykiWmPQ/CZfDE5ULMVDFJG60625OLCogxsnYN47JE17LoWRL4pDdCAKzJwuViaW/FTFU3dLqPgZAxu82JJ"
    b"R78w+zEvjNsw6EzbftUZmK/Zym0+PoWdzlvIvRkaSnnnWMKGH9kYutoBP48fgZUhJ4AjfANk/S3A1+AmuvPqoZqlH0lpX4Bn"
    b"0o9iYMUl7NhQg4ZedpD7wwz/r/tH/7O/zahn00msFFsHxo8G6dn1Yszl43rg/KgarUuO0BudKjTmx02YenQZ/GoqwOMj1RCw"
    b"UIMqPp4CPzrP4Yq2H/Cf/jfh/8f9o2X/a//bDj1dsk4XSXPsF27e+EEQTmpE//WFddNXhMGx2xqwumE6ujfdQt94cYhtUGYW"
    b"qQcgWS4Jh07zMM/1vxJxZjk6OWkS81OzcChjjOZgH2eLayzxP4egdKUMDVs8cd/XnfAjLhhlzCrJkb0fyV/vQGrW6YnFftOw"
    b"1/kIOqnz4bzD4njm7mL4vT6a/soPo60H6ojUYxH2SokgmzLMhbK8Lirm+Ia7d6MAs0d3O9bezwOnTdpcnbu68FznEuy8cxek"
    b"7WrRZ1U1RAn10LOLgvDd91TUeitBeM/kojBNgBMeMVg2vwV1jZdgrWkOZ5buAbqaXw0bBT5TcXkR0GupIqq3fEhXnzoAlOLs"
    b"f7qsy44m3KZ4FnbtVQWPESuGDFUwDH8fbLuZwEy3lmJ2uwiThi3WGCElSsITE/HYhYugX19AfMq2gHh6Iq62zMQ/PL50Yl8m"
    b"UX2kSPTP+5Kmtal4rv7rdb/oCCy/FAY319RxlzyIhSlfhZlFt94Slwc7WINPuvCKjYQ71uYsxykbJgOAeW80Mc5uMSt8eiZr"
    b"OycVK2b8w/bCU5ictxOWXtYgGoc3MBZvJ7+xMgjsA/Kgdf151P6Rgs5Hu1DH6Bxe9vzFaeo7RZzPH6WuW1PQigazjQcn8/Jc"
    b"ly2S2MLWqlWgzVIbtnuPPSu1w9jglWsN7ZdzBXu/PFoXOR+lDxRBydyVqPAyFnKNsyGqjQD3SAJKZWbD048hWFUch0Z30jly"
    b"tX6wxC4OdUY60db0D9d3XxNOk4hnN/rmsLI8LTilcjueYLVZkw1tsDC+EX6d/QBSQ+VQcvd73YmEc8CTpUkN9j7m3m05RTmf"
    b"7MiC4ScQP6MR+PwGSbCPFco0euKKxSVYfNCee21XMJV/c428Dr0GktsbQaWcC+MWLIo/+Yjt1i3ouFSMzeCsYe3tc1AYb5Ii"
    b"pXsk31OA5dsugHlhD0gQW8QFz6l4brc9jXnGhx5V3tiRN5fGG10m3YqixMYykM5aWorfix7jiUdzac4uMfanjyirdv1q3ZK/"
    b"vVjjYwdSM5NQbP9iSPCWJkKzPOGSd5ZByr88GvtvhoHDHiXW3Tgf7deOk7+3CNs6wgLry0Wxi2lYGiLCNExydfLTZHzy6jQO"
    b"3B3hVHoYQO9UQSY83QJl5jiAls8IlE3RhuU3Ewk03yYPL/pwFojHETvyACem59Hk3hj8y+0hSfJ78NPEHCaI35qRmCLJ/Nr0"
    b"hrQm7YDv/lH0h38v/nIURQt7OUh8+QkkPgiCorAa7DJYjUwsDzv9giiJ276BZl2NJz3+ooBKw9T4RglNbJCif9btw1uHEsFT"
    b"tQNyHeZie3A6bqywwKNt+eTEkSxIYRvhxu5EeHy8nbyv02Aj0hLwUD0fe149Da3KKzBMUIsq2C6GtWHZ0HO7FE4W9sDRm8nE"
    b"a24pHN8UhwM9OvC3tg5eZCeTlXdFGKeWBJT7xOJXpTRor98PRe5jWPNtMbZuC4ZAi2ho0pdgT1R3UOVoEeZhzhtstJ7DPBn7"
    b"CiIfubjsjhqW/ROGEdJIjwn/BJOQCOwJnwvv0GzSL/nSe8s1kT37Dft+d4LGj49UY6oqa56WBL8/9CGmzmBDH92C53wLYe43"
    b"IVSUcKJBAt10j5IUO7RIGn+sMIKpD8rIjsxePPOeJe9rLkAF1wTflNUZGDkeh4HT57DrUyxUByhCveU59NF5hsXO2+FSVg1W"
    b"Z0zQ5bbXwN03Ezc/52MVQ7XYu/MfIJlcq6iTj7k5/gMyUw6x8/nX4oO0vbDF7zMuF1Vg1+3WwuLfaiCb0g1fNzXh47o+UnDa"
    b"GC8OduLO/FKUdT5PwW0We2rrMDImR0Dq80doWZ1OZA7x4bmRvbDgWw7Ni+YYaPeWQ+hwON5X9cYnasG0XGcm6teegoabITCu"
    b"IMw0PuSDhuMFcPvuXVj63RSW7Jyg3UPH6k4k38KI3cfx6CpF5sf+1TTA8St5LuPA5kMaZsnyYt13Kfb+nBrMfzmd+eOgxES4"
    b"yTNKVxcwjEYGzhNfwPWvcEDb7jww6t8PhhWf8Oehn5yjpxrQ9ls3rt9xGThmgbRL+QY4r6gGru5bMuO1I/ZuM0Hf6ndo6zup"
    b"RSK+oXB8C966OFkTIfNQGqXYrCVh0OHWd/31kmHy6lIe7M89ibvGEsHQrQbmLV3GFX0VR0/+vgYS+yj8K1ClCQt8QIJXBUt8"
    b"LcC9UZhLhrdy92zrRDOBAtRrlEdNHmMYWs/LDt6Y9GkzO8lB88P4+PUy5HgnYKddKC7qDEOhO+HQsj6aZHbsBjt5ZwiXDIXK"
    b"y19o1rwU3GnyEXedXECWNL4g7IfntHCnMo23d0Jzh8fwglUjeqsHkSdxLU39rA8+I+ewRXOCzjmXRdpNc8GprxwcRupo9l4N"
    b"9PXzBH0xBcjTVcaDf7aiXOUHTn+1P6eJ9xet76PUZPcm+vDcOTg3X4o1NSjGA/I1kMzeIOtPFFNbNT2yufoqKh9r55r2p+IU"
    b"kU/YwFkJdrvs4KfnIKosvQ9ds3xoe/40/BNJIOQuP2qvrMPdW+VwwD4WqwayiKdbIibOUKW6sw3RR8UOLe864me9QAB6GuJ8"
    b"xa/bcOvoutdzwHgiCt5Vq+G9mofg2NkAsjoD0PdQAZ8LvoQn2uHAbzWfJut8pOv8LuOWqGHw4JVFg9Bv6GfAUpWRKoh4+pO6"
    b"ufbAvycu8Nq5BO8WDtCo3UYYXLQKhX/m4NMZvQarDOfiVZn7KLzyOSfbOIEo7A+BSrtX5M63MzQoapTYHRgixz45cV9NbcNF"
    b"FRkGQbujIWBVNDE0qMW1BumTOqKEvqfqrOt5Jbp+ZC5UwANs/FOEO/9W4p6r88hqwTis+u0DX5+8xtblrWTHW1mIVDqDupL6"
    b"UDAhguYwl2wvHtXt6HpK766v4Qxd7iHK+YE4ckYCVrYdRuu9V1HWvRtyRONRLdES7jYX0Byda2R7DC9Kji6AN0rn6F4LZXJm"
    b"YC7QJjOUFDoL9+qEsdHbGpXODOGwVSWMFgSi5EQ8np0vQnv1I6Hc8gkKM4YYOPUvfasbhvP94jkK3mMwIDFZw6I9KL3PH/wa"
    b"o+BrRSFu2QsoMhAPJmc2YvOIC/6YpwG794XTJfOXc1Rn5WFNtRfWSKaDpXsKxDocgqPF83CmwQxcxx6GkIPbQbxdmn3nEo9K"
    b"O3jpi3AfOl8LibH0OG5YIMQZX1iBeqY/SVMAD/tt5wfMK84gAXdFcbdGHAjyZ5Ox3j7S3v+aVO7UgwjT5bBHQhZL54uCq0k2"
    b"fXrwBC1q1cQb3wbpCncfMvXTNkwMMITwnr3g//EKWe0kSHTrU6A69RGN2DgChw/6kbI3hrDF5hh5+G2Eqmwvh6odYXT/5bfY"
    b"sZaHUZY8AW1nOtGl6hdsbsqEatNIiFWQY094T2VjMiPwuDXldCvV0dzP+zF/53zm9bHDsPjfQghm5bHDedK3fn9NbXN94Orp"
    b"V/T8mAh0x7rDxN5qHF2mYvAztBXXPTtK7F/IUsR8OJJXBVHJluj4UYl87d4Jf9tnsBLD28mDgBjaPVaB5zwD8b23Hj6NXYW+"
    b"t+zBzusm/inyoPqnojleHmFk4b0r4Jm5icrIy+OKZjF6Oy0VbO3aQeWPP6nfGk94Ao/B1GYp9p9GILE3qYR9u/1wsWIEDs+e"
    b"DiKa/fDJ7DaNEuTQdZfVQVC2FNd5T4XFj8vJGvcaaj8xH4PPnsLFm++TCYsdJEz1I9dIdXptWEMzZlXeQ8UPquhiOQ1FCqIM"
    b"Hlg10+Y15vSjawTeTPYld+S7iJDSJL71ReIs4SKOT9o4VUlZD6m/RyGoETknu0MgKHY+DL/dDy47uHSTtyq8btoIj46Uocs9"
    b"Xryut5ZmurMcC+ntaF3lDtpGp4hupwvKJZvhtc5PJLakFNMlAqHJYCfeWxeDmzKTYbFvP7o9u4+OAbn4M+knFdqUxi7dI8im"
    b"PjpJeP+GsO16e1jtjpu4P+0kvtQcw3lJDci3vQ6FApzok2NfOc5aOtQvuoyExp1H6e2uoLVYBNILU+Gneggo7hqBfVbtdM38"
    b"Lpg41woNE0VwOOoYWP6+SSqd3uJZ9KbWUXV0u14u3VNbhofEQnDNVhPs/ZuLLuE95MHNCyDgo8Xs3NgH7Y3/yOF9PLhjhSO6"
    b"nhFhzlQjFeStBFW5K5yKrjEqnuABAwUruBsONILlm1vUK9Aa3LbNYnc9V2YXa+8nnpnizLYzZmRo/mY4LX8VHkuMQ8N8eaZk"
    b"6U/4iQQ/fenFI1GL2bqXq5Dv13F8eLoOZT8thI8XeVD1cQ0mSXyiNn/Xg8FwGZkep4dRC73g8KJWquciCLIlArjqswwZYiPA"
    b"Vmcp5m6JxecD/diRuhv0pqvCipfiYGFjh4sskollZTMqaZ7GqkXieLl+mGrucMRm6SJiwF0M065rEnXbPFxdl0/DbZvweXcZ"
    b"DgheonxJPDTuuy1pSmrHd/YniYdjOloGDRMGXfHTGD/b3xiMdgUxJPn5fo7IDn62Rz6Q22IYCUfWnoStv55wFmlF0s2755N1"
    b"1Wfh+pJqzv1Lr7nTKg7jHNNsojBeTQa3WmNdOCVHj/HhyI5Sesl9A/fOpRJ6dcU6lFiQRf5zTs6176Bq+/+SV7yX8FlFKHyp"
    b"OI+FJ0XAK8Scu1XdBhy+b4Q15AnN0O7CgsZRzh0+X7o5r4zI/ZTFBXEZuNfGgiaHyUJHrSS8KWuiRseu4pT4TMhWTgbJohZ0"
    b"671E6+xEyZcpPURMbDmogSWsciqH3MitKKAgBKhmD5GCOlgKIhwD3yfk/Kl27D+dS/8zk6nDIx3vD+Zj3At7lD/ciuJLzuNM"
    b"xcmYVm1HV/sBnJ37mkQ+fEoyN97Gg1J76ZK2QE7rNkl4m+YD78SUwSuugdMwlkoi+GVhjrQk8livhk37/Um5YgjOF0vGNW3N"
    b"ZNi+gM4MnQd2S4qhNXgfrC3LreO6t5Ow8gw81NaJh3x00ejHHlK/bRrU9r2nIsdPYOSEIayvNEejtOs4LToJKzVq8FiiLrq5"
    b"1+OFiaOA/JawzCsHn6+J4YTWHsWRMoKDt33pu11yZKa8HfXpbOTesO+BGx/lmGDVObizn+BNcym6fZoL+J1oAIdj5yFxWxcn"
    b"eeEC8FbXwLHV2pARnE7tubwoe0SPPDZzAW6KIQb0F0FM7GaYLSaKt7Pi8HVzHhxavpSzy6OIaOpaYO+wCPu1IAjkNs+AS38W"
    b"o7tXOqlIKaLyVkthmt4crD/2CeOuieDuu7zQYJ+Jqx3HsMXsLG42vEcttjXjg9AJTH19Dos2pNBCnQm0GcrAnSM6+OYAL/0l"
    b"6oCe5U5YEXAaH/5KAZaTB4uuNHG/vlsGe7tnwbk9z+gC7zAM/OuBqeOPaKvgIJX+booB9BZklYvQxeOXKd5wJN5rCg1K33Lg"
    b"+VgxqQkuBm2RD6AlfxLcv56EZ/GA82qCOQZm4SjzqQy6eSuxp2oA7Y15DJxixUj/jCgcPGqNYlaX8bePDqxKWIOs801cYNqM"
    b"w7w+YLzmAW7cMZu9VpGmn9QhA+r9N7E/6gOHhvXiGy+KzxtGkWhIwsmGj3VDnJ+0P8YEG4csEd/ag+3Lv4RTW0/ixU9ht0sy"
    b"t0E/D0++tEeVWFnkoTep9GAqPvf1gW8mlXTx/SvUxQDI4Ftt2Fq0Bf2iRODlxrdkQ/JUTFiqBat+mOG4azm5qLQMDi35RrLb"
    b"M7lqH6VxUVoebPPR/D/nK/337tB/z1eSz++D8MoBWG78Bdc3OiADmXjtVT0+fLIVCvc9+//sL/3v7wspXf5uAUdfn8dvdC+e"
    b"rtlJbdtS4ba+KPzQjIH5ZkKEFd+NCberQTRYhg1vXYhri35wryhM5rTiObcqSgCE/cNg2nA2fHtZBvfMPxL/44k0af9luuGs"
    b"KTMr4BlZl1mPd3+exIJdysx3h1qq4syLC+qiMSI5Fex3RJMJFQuyuA6gV6Mew3qduPzuLliouJfqcN/QiZcO0CKZYzBNeNK7"
    b"LQjAONPvkKjyA1Z3t5On+83AcVSBGet+TdofqnK3rfjHdXacz10qVwHCqZ6wzfsL1+y1Fwhz9OHemuVQ8l2IiZxSh1unjeM9"
    b"63nw5EIudcJ87BD4RrT0P5ANhk+4d9rdcH1YOKflvTx4SczHO3zH8ca77SiU0Er4vVdjxzotrsGpg9DQc4L00ST8XTepdx1E"
    b"0Hh1An44XoZMZRNH5aYyfvH3J/NfI/zhtYJlLk6QpdMDYWV9VEioCRn/A2BnmwCJ8mdAr20TrlTno2vDJqA8pBDyxQ3pmpv3"
    b"cWdUD+2f7kTfOB2Gc0KjXOugSDx09zvdKJJMPWgmXXJiFqv9RwVvbr5DZHQW4w31BjRMyQOr3zvgi00C9ZoqgUYronG+cjkq"
    b"ye/FO0wVLv27GSyD1qHu+WvYZ+KLT4yGUWFoPaoN1WLIYWukOznol3EEuw706csppqC9Ez9u/iuI96ZeAJPOMe6e99VQ/ioD"
    b"Zh+UxK4XXBhndGhdcz2EzSyH/E1FYM7Ly9wQ04H5499hU4k92nd8pAtWBuORKZ0G7mvk6JYODch6OIWKN2Ujb0QvCtzxxvdX"
    b"r+Bhi2As4WZjsHETUNsE8uHXRTz+UQHWy14Cg6KrMGc6D7O0x5fz8PZO4BctwMO3FUEi9ha+9FgAO3JuYGi5GLtnyUoMu6MJ"
    b"JZ9f0Qc2SrDIagZ8116PNteHiGTHNiJ0fCvULv9Dvkauh237MnHLa3NYb/WKLpLVwIx5v1Ehsg5tK0xRI1gbHd+dpGtrs8E5"
    b"wxbcfS/CP3MP8LRbxIxpZIOh1QkUjU6FztNijENoE33f4Quv2qqvq2+aBt6uTpytzvXo9bqAM934FNRXPoRRvjjwePKHLBx3"
    b"hfW/p9N+qVtE8/wy/LvuMdl3JA4lTWbCqTfnUN7IC7S+bcBUkeP4r0MK1ulngLnYP9IX5oUSe66RE2GXCJt5ElsDq9B9uROm"
    b"jSVRtX9a+NDFHq5kn4IXA1IQYNhCAlbW0PahGow7pQ4Rrhdw+umFdOiNOGgHNtEneUpwLsYE1N9qYKyyEz5KZ+mgxjz0Tb0M"
    b"tsWK0HelEVYWSMHyEkkMX/eC2C3bDNVakXW2CUGU/xyh2V+swMM9Ah8InYa/00rAdtFapPEc0PvuASqtUXg65Qye/HQMq/kI"
    b"Gl+IA7GOFcT65Roq3pwP3+/xQvNSb9g+fpeW72inBat4weaDAxFJXwbLdiswbhfO4iFPOTqamEINhBg0FWuA/HEeOF1dzd3E"
    b"F4Uh2nOYwucMnlTWZUpcdDh9Tl7g1beX1E7wsy/mJOOvJsBIVyXy4dVZzIpXh20/VkGHmgQYRUuyWavbCTvbBD4oSjIT/e14"
    b"O9oK5Ba2wW6RWyhY2kTSMRIczg5AWtcFGBixg2uCcaAyyXG7+pbBOjM1UCsW41yQ7oOkrjbyUWYD7K8gmLVoAte4roRDduqc"
    b"G41CYBhrDvFcLbIuKZWuJ5G03DMONmruw3prZeATr8M19q2cL62SeOaGCWb3BYHrgRquhVY17Gr+DEkLq4jr042c90q+8K2e"
    b"IbGzZzDO2kkgH1+Kwv1JuDZbEmWVVdAjXBZnKESBh7MJUfBUheb3Wtc/3jXAmDeLUNj5Wd0N00Uwfe5O8F6yE7w4D6iJ7AV4"
    b"ym7DnT7ONLXImr7jxv7nTgL559tCRhcvw75/Z9Bm0oe1NFTR6bvB4AvkYcWSBkpSLbBqmQSJwfOkdlYhXv98gLTHZ2PSHwnU"
    b"aEngMFcWg+K5RPr1hDW4m7jBB1MdovlFDlzfl+Ku2zm4O72BPH9UBLalu5F330JwWloJEm9tsclskE5dE1vHfrCmfKn5OKM5"
    b"FTPl5ImWMw+uG5kGzT98IWcf1NVHngRHnRVoFj4dLm3fimdOX4aUbENU1nhFPaMVcKtZFWRek0arGd8JpGaBoM4I8gpOwRiV"
    b"ApRmD5FtoaqMw0I5Zk69IjPw4zy6JRwmWwKPYfv1YpCNSCeNr8dBysaENTaTRh2lpwDJDbg3Rg8nrnzFhR/iiVnXJZoxOItc"
    b"0D6LiRtegmvyXLw++x1wLILhspIXvG8sM7C69pEWVA3AXuNa3PI2GPftCgaesS/Q0mKMVd/84YSRFb5Uv4tveJZj1DhDDX7z"
    b"oshGG7opNQGv+4YTr+WW0H1qOex2tamLTxQHp5ZPJDBgGJr0i2CXugD4BeagyodEND+zkSyODDH4UjKIH31mwOf79cTlw10K"
    b"0orMu9p+vJZ1h3zsDKAWnwbp7p3TGb1cCUb1TCFh9uZjp+tZajtNEM9JyjA6GaLM8LMxTkBBHQhFV8GUOQFA+R+CBfMM2msO"
    b"6i+ougsPMyao8+NICEq4TScSDMHczh46P16lPBdSMbz4Jt3kOJv9dmUnjnV8w4ToVmyZiMPrxwuxwFWBFV/Ow3apfqV7Of2o"
    b"dug7nV3tRT9JvsDAX5N+r3AqWfslDqqtVOsWdFHiMKDIBk8NRS+Rlzjuy7D/bv5E/lXlaNWogSdEVuGzJ/X0kv0tsvtKNMao"
    b"a4OAZxWeiVxKD9jswWT9TxzWdSOan7REoeFIdKiZA2tmrIHurBxYH/2eHLLsJwVV28hx8zi8vfgl6Z09QD+57gRbeVMwr4+j"
    b"mLwQtp7ih3sjkujofg14pFzh1IEQ4B1dzoyYCTMYeA2PBXnAWY8cHFlVgDJ6NzGKMwaPp+VCV6kRnLYtJ63XjbFZJJSj55BX"
    b"t2ihJmg8OYoVIXYQflKAqg9OQcdnjehEJ/F3ozrTk9VG1F+8xZkP3Enb0VpoEI/BmEnMrv8NnJ+TaXzvPBsPyvdM8tY0RjP9"
    b"A5naGUYcl9rh0OFfuDttHfFw+0wlcyxw5EYbxtefQsuPVjBndDVdH1mFrgvToSN8GtPh/ovmj5pj9shtXPLVnvvHTA5CDipi"
    b"5dEnMKObnz3TY4ybAgSZNaOhoJ99B2WuZoCRWDptlbvEvcdJpL43JJm40tXcfbNmguibfKptIsw8Te4n8Y+NoT5hRZ2K1S60"
    b"8exBo+NfSdVmafzyVxOby3VReP9FlDlxiLZa7oDGvRm440wG9XhB4YWuOlrXh+Ddq65QMKjGcuZNRRl7e1hso8vKrucFkRdX"
    b"QSXmA7fdDcBz2wU4NlGFKUIW2AQFMDcpgy64kE0aTJ3x4FZB1vJPKtrCKB49UIqd8W04s+8dV+B6KYgNzmfMOzYwd01KEI0q"
    b"oStHGPycprGXp5+md3gEmbv3jxD/nwGw88cAaAa3k/NyFjiwci7ekxmmwvtPQsQ/dbjv89Pgzzd+5oWJFKOmfJvy6XJBhMSQ"
    b"U01XsMp3DRKnp+B/pBJWlYdwctVroE6mHnb01NLflx4Bj+AU8D3RDrO6ykCzXog9oGwOutwaEFPSBEZbill1voeMP1iCh2bz"
    b"MP1uPSh8JAzZAAn4tYqBDEchpnyqIza+MCVBR4ZQa2ATWBoF0BXLp3EMosuh8mEvdqQHo71cP901d5JXQ1fide3F0DM6Fxrk"
    b"FTlz6m3Q5ow/55xAHpQXtOBRhWKcudkEjZwJfrCogYCrnlyv7FK0Gq3mLsjzhZmKpmBSrkgF59rgpY1XIa5LBBJ9RJEjx8uo"
    b"Ou7GWRaqIO6Rxb0idhA4EhWk73ItsjtXQFZ2I+gJFuDFGU/gwJoMmjqfi4WHpzLWq/7SZ6rpsM3Oha7EN/Tf1WN0VnwsdD5z"
    b"JHl/j8NNJhaOmBjjooQqtHlTA0XpkrBhrwLofN4E07rOEDP16wb6ngNcxRhPeOHwX3WdaVhPX9f4m+dJJRGVJgmRSvTdaxOV"
    b"aDAVZQghsxSZM5RUSppEKaIkJQ2av3udilBpEFGGhDTTgCKRv/t5cz+/+7n/L855ta/rnGtfe6/1WXud63yugnfuXEwx6SLo"
    b"cgeUdnrAFP3x8K1vLQhcV2A6j58B1WVQnG8AgmnLMTotmZkEygN/bRPTc96Hbofu83UixzCz/kRccTkNYYYfWl4jMPniXMjN"
    b"fs9eHpzD65SZB28bBvk7NZHFLrqJa97lksH0reDnZoBrjpiA/zVb7OhcjI295bydzhvxiZIMqOc85h8fG4eJ04/BxMqppHKb"
    b"BFivCWdFViIwKVobTQaN8OZqP9w8ZSp80w7G0PNX4eCt9bjnwxSoLZCAsnc/iI9gCmsy9IauhrrCzOL0oldyO/gzu98VXfA5"
    b"CSdORkNElTeLdTYkITrnYPEsEc4wvAjWDvThu9+JZKJrPorNnQWtpADlQ9fDaJEidqXpL5+V14LInzvgNCYDjG8oY812eehx"
    b"lMEZGmcheIYpbMpfx8a9Xs3Ct6Xi6htTuMiEF+yR2g+WGmkCK4KOsOjkWUQj7R20tStCi/VqjPIYRu/OIPiu3w2J/FEQ1hOA"
    b"+Rt70W6fLZxNPYkS7SdZ59gIcP/1m0yZGwkXzhmw4Je95puD9dj8rg3EYc8SnDH8CNe6d0Lvgj3g4tEDFz6qcL9vXCRzCsVp"
    b"odNr3BkxBDGGqcyppgBP3Fhjvk6vkpzSzYBuIUFcH+SNSXtjIC5TlqaSLiDxW6HxxSXYa3WZN60lDy9hN1lcfQE2VeRAWPw5"
    b"0lHiTua98mKKns9g3+wJ5MLGHDi3w5Gf4J0J8m9vQZJxGMR3K8AnugNaT7Xz8h8Nk0knxPFp8/KifNlG4hUjCC97RfDkHw0y"
    b"mHYEZh+mrOueIeicfYwevDcY+S0QVh1Wgmp3F1gyeIN9NXUnCz5OQMVLWtgPiIdMLxK33qN8u82lWLKqFINtZsKCk/G469Yi"
    b"1pd6nYQWVjO+pDh7lPiOtLauxj+VPcgr0OKZ/zTEDy0jzOzyA9ymHcLW15XhvvmR2BZoSBKq7ICvYQSz/bR4eweioaJ1Ce/o"
    b"4Qh87lhBJH/NhrzW9XBBShxFJe/C+7tqqGqmBosmfi7iT2Swd3EM743RMfzSuRXGDh4CJelg3K/0js3Z1YUJNhLw4+dk3FV8"
    b"CVZJfIa1j7XxuIII11wvxFVv3wXDa57yZX89BDeda7hdU4cdsMox9z1SiHoWHC+k7zBO+f6J+MungomKARzRLcYNRkHkMqSx"
    b"3R+MyYqMTFSLLOS58xWgTVkF3cRiwWL9WT4NGYO8Emf2/akHi1Aqxd3271Hpfg+ZZ1SLNlMqMLZ2MnnrIkyEdC6yXYu0YOjv"
    b"Xo44gpC27DisWp+DIkrR8GlJMNadyyCfqs5B6cW9IP2JMb1KCdT7lQdv6urg20gLiNr0g63bGeDu+BWl5CfzapMDwOLoWbjt"
    b"XYTTPAJR0XoJme48h935VAAZZ6tIpUcuP+WJBYmI8IRFm1JIxpW/ub9Rq/CN4jY4FHuDvLK4Ti7VWOAHlVC4vOEMyAptQ+NW"
    b"V7xR4MimHxEHye7REPnpIWpE3cO6x9n8H06SgEYJONuxiJ28uRwvJPHMw3Lv40K3GBzeMwNMl6WjtnMQ3J9/mH+BBqBB4Vxo"
    b"sopBnVXn4FiAGI4zBHb5ti7LPyyCm8p80ePHa6Y2DnFFy0n0HJbBvC2GbEyBE4asOIAxzpexpTiIp/S1kL3PbsOwwEGyYccH"
    b"klZ/Azy7j/+tJTPZii5FMLNwxKRiMVRaeR5dV7ihu8A9c7JHAYa7K4qO/gwjGVFJMFPZGHXsXxGDCdPBxJ3isz4z8h/nS//b"
    b"r/hR0xdb922Ck4JuEPt9EFY/3gz1/fOZ53RHiKIF5v/dj/IffsVVU+bjtjndUHo/A2d7y4ForS3K+BbDbT9zJPGv4OWGBgzT"
    b"S0AXGwdclcvjjxXNA43NpxkVUqbHzgdCm5kfWVSyHi32b4NgLydQbpKnluUS3OrDQ+b1nXJgcHMlafzLdvucTHG1TyA+lFOn"
    b"mS9jyMnJ23nO36+C6R8xbvSHOqg+JUTHad0nUZ4PcRzLhH/14wfeXWez1u+HY94jYL1Yjm6/expnbWohAu397ERbGvN7XMaM"
    b"xQcg+34Z3hluII/nuMGZmYqc8gIJ/GTpwvvh9ZIsKjWAUgd3XvA7TYCfXsS6WRKspgphW/gQKMteRbkNSWgWU4NGo3RBUQlh"
    b"VJsg3SgxA/bPCSoS8eknNvsu8iNT7fAovVVk05IMxifmMinnSRC06zOpS76I1Zfe4QoBT5hhMZZGb72CaYNV4F51A2baSWH9"
    b"mltkYZEnyOnx4bh/DS7pM4RdmwNgXlUkplyTo9qXBuCJ12lIz5KEgmwX6BKaBF03BxEmlKM4qtCETY/xSWE5eXPTDpImvgX/"
    b"O1vJx34DPJEgTrPEZLgepxA4/LYdysUXQ3y2PngMfIRl3gWQ1JYCMR9P8r5u98FlgaWg7/OSmCeHkEP5QtxPzhLmBU8CzSWJ"
    b"TOaQJA0xG0/M07/izvsbce0ePvMaqwk3L0nAgqqtOBJkB2Oyk/Bl7VPkHXEF6+Y8nBXFx+dtZ0jgfjtsLjwN9/MiINX2LN7a"
    b"Go23LePJ7se+UNi9GPzvmoF35jhO6mkiSBWuhA+tt5hNwAGYOpAAYXMaMMrQmYU8e4gyJwkHUZPYpLsyKJFQBcuahaHnigWu"
    b"r7uA+eW+TKvwJYzeLM0pHvaF3yarSVneT/yxX4MOXDRBrxFZbvwSE8q9vcmq4ubyT/Hb+A3uJaByS4621Hrhi2Rv4rO6Fk46"
    b"CNInN2v5/j2OONwsxh3LECO80LdwtHOYufpVFKay4xB27zlMbqkhI6/MaPtLU9T5rMTdcfSE38UKtMdgBeyI1uVl9MtRlxN/"
    b"yNBOO2piuQK3ncsBnc7LZPwRXbQ70ISWPmXkkYcBxqwXxMVuP6B2ggSVyf2JA7uFuLc/OjBC+SZG/UmGPK8pXH/bTawN3E1e"
    b"mwnBtuP38FF9Hf5aK8qpnG3hLX1WZy5ZqUE7BOMxp+sUc44rgAMnKuCe5Up6SIsH57ONMGHrI9jpY4c9tg9Jo7YaLM1qRL0x"
    b"HXD4b72xP7epiAsfS/ffngGlqnuwTGQB7HDPAuf1vnjE8SpkfS6Hm0kmEGayn7/zhR3JrRtNY8c+B/75O+R8cx38pv4kwq4a"
    b"9I8bUsG//LqmrIm9TKlAV5MiCMwQ504W8Mjdm7fAsOE3tL4xI45hlqCjWgBC2gtg3OzTWPkxD5MkpbjO9dfQ6YAzf45lPG4p"
    b"GyAjkdlgvNmJeNYehC++46n5hPHwO0kBF3RO4K7r57OX7smg7H8LBupaUOjaeTi08CIOnS2DOdUleGPJOjCK1UHpKQ1kSbU6"
    b"nbIUUH2BPJ2gqcc87M/x4ku/8/q2voSZJYx4z00hjvx1ZIWiA5gLmALjTeDc2qJBvO46lLJL5LqPM25/dR2Oyg7Bb6YG9/RU"
    b"8NSeA/BjnQ7nsMwLY710Cr+lPyZLwiRJ49f3EJf7ErquinI5y3IguecLbDw/gWvgvYCQ00sQTKVZz7lvEJ9/D+bXn4HnCb1g"
    b"mv2w8OhxN9CsO4+7VmWz2TItuOGiPIXBT3hmnQ2bMFaKCw0vJMpBzZAv+wpu85ZClFYD7MoeDwoni1E45BY/wXocFfGZxqXE"
    b"3mDCDy/joI4YnNUpgnNTapDPr0P3unwcNfodJF5YiyrsO6w44k8S5H+i8jkv8JmRBBGVKtRmVDmzNl2P0+xz8OtEypI3nCZx"
    b"Ld0sIhFg+cl48wM6nXBWLQA3HA0iO5bH8NpKEli2SB/MSuCYteprfHrmHHp8egFF/s3QtucXeyo5BstfzwXTKS3MtVoK55Qb"
    b"sZyj51H2LgdH2o149rdTQSbjIr74y2kx8dKw008fVKLL0JOfDk2fH5HilV6wdoYAd8fsOjwVVqUfjRvJCf1UiHEpYSNVE+FT"
    b"1lEWWS+L/nmPYFjbBGdkduNvQQOMaElnXsOPIS5qENp8zOHczzJMiTSi6mLCnMvsBjLjgwC3vn4fqEboULl1R7FiZw5q9zHz"
    b"4xaPMDNHilti/xBGi9K/8xcN5llq1Ct9AJcqvIcZVfvYliOzsV7Ri2xb6APlK00hqmwJ+TWgwh3oyCBm0hHY2D+afl2nAnt/"
    b"1hP1EV1qnTOLjpYMh3zd90gXjcarYU5kuLUYWrP3oPDudSja04KJKWksbl0AT8i5FR5Yy8KHinR8PPIJ0VWVupWIgr4RH4Z/"
    b"asPt/iaIci3DPKNLkBe2EeV0s3DXCzNQEojEII1dUJlhRydv0+dMz7bC+p0pOC2sBJjPasw5uJ7+/qTBXVDag11Nn2CgphDS"
    b"h0XohEgtrt2qCzwE7PG0sybN+mFEPex3kY8/5LgxawbI8xPL8UxbD3w22YAwhYc27XZgm7+LTa+fRi/xhVj7TlukG1ayfTEO"
    b"6HJREaZ73yMySesgdnE/fLRJxAPgivVWmrzHaAkTTYZBSukts9wswlu0ZjJr2T4EV5YK0M2KWtxxp3K0qzuMQ3OUaZKsBrWJ"
    b"GAVLjk+A6do1ePnLQzjzagVc/3WYRavlkkWqonTL0H1cu2AsCnhI0vCZEyHs2ShMES3GU0a6OCHpDw6cyoTrVzSovuViWOOb"
    b"Dxnn8rE6UJBe6JGBhzHFKJKdQpYkhsLE+/NgdbsbbF32CCISV2GhcSRIXy+HbzErQV7DmKx+MRFzPoXg7gWjMez+CZ6bFAf/"
    b"h6/+7Ufpm6eGR6tvky2jVOnV+JW4Sakdpn7XpDcte6DuUx//v/kVjf7pV/xTfh/7ngWi35LxLOrdMLEsnUM9Y5Xw6o9ulPEL"
    b"AnGHIaSNDn8RbgmJ0V9KIi5pcGuU8jBuiwhdjMP45d0rdLhVC+l/o5D82Q3Yb6jDFf+lIRvVauwbbQMhhYl8JXyH/QIdwFuv"
    b"j1oSenRN3Dg46LAGPM7egr6UYtCdI8EVqFdhRJoY9zA9CX1uKNHba6zgcqQsfjSaCLOXx8Iok0yYf1AE/ccGgf93Ac73UTkc"
    b"EzmHh8dJ0Q0X/7BzIwNw6XMypm6agbc4VW77YnHwq96Ipys7WL/ZWzCpFeFEk8XoCfFgnrLnHLgqPIK/TXzB4asCzbmRwNct"
    b"jcYdBkZcfd89MjejguyvvMDP2cj9069o9L/8iq/sEsl/8yvO/E+/YilaQ9/eITy73IFTHt1MFu0r5qw/+HE13HMsrKnE3t8B"
    b"lPBOUuH5XTyn8lTayJvIXTmdSs/3cLjwQAYmjKvDY01WbPBBG/yRWcX9fnKMi+MuUJSyo85mInRMIIU17xzplNvWTHytHD7e"
    b"sJBj7bW8lf4mnMdhY67ZwIaujtiGgtc4ejH3CG3eNhf3rLrEuev4ctmxiXC5sIHtVLXltlQnc3m/oqhr0FSiLnOHJsdG0mKR"
    b"Gvg06xQWNKygO31s0WLMHTzue5NuGdGhK1VyMK9dk1t4xwJcz4Vy4qWX/8bm22h0LZzrVtXl5mnW4rvKu5AZe4YLiX4MT25e"
    b"oKvmBnI+w/NgV1MQNyvdg/NYL8v9Y33P/Idf0cT0ApMe0KJTitTgq8wRjOl/Sc6+joUxqS3M7lIE/W/1w8z/9Cs+033KylSF"
    b"MXnCSnyhvQ6m25TjpoFguPelGI1PGcOhykFwklKkhYbiSK87UUunGrS+tJpmh8WYS0bMpbc0b0DQBCGSUnsD1y/9Bn7jnUmC"
    b"RzE59CUAw/0dsN1EkgV7zMPz/mdA8EsZ9nS/Bl1NAfJQ3JweyNMGw4heFq6xAbwLu3Cf9UEiLybChQoL4o3N0/H+mArM/MJD"
    b"BVcLXD1oxWhtJEsJmkQlB25AYZMDFkpIUuPWIcJsvNj4cUFQ2fMKJ/6LQat1wExHETZLiHCShtqs/U8CSXsyGRPaGlH+iDNN"
    b"/bCFWvEIjTownaQ3LqZNl0sw7cV+SCyahivtWsBkkh699dSAVr8IppX2pjD6ST0WNz1md/7GHdtyBVxopsHprX5C5vz8wRzU"
    b"5Dhf5ymERY9CvTs3YJXUFnh7vAXs9+wH0fjVIDK4HRRNc0n7c3/IGGOLpfm6dK6OCMb6JROLpXXwYdI3mKARxDJ2T2Q/ruyg"
    b"xoY21FEmBMdVnccsmUtwcdJCTtrJBWM0R/ii2+y4YP101n8pCecGBKK5ugDnEHEKDv0ezS2stMCRJ1lEQHnxrA2vBmHrklCI"
    b"kNOAaTkvQFoLSIPSAUw3SyIb1y1FyVw7rHzxkay7P4YLvaON7TYynK1lCHlnY0quRp3EDa9EQbhOg3s2IxG/vBTldJ3iUbNx"
    b"NOFeBaHfqlG8KJTkPkxT4GSmB7MXu3Px3qrZuH/pXTZtTCCL8HxEDLadxedrJKjic0Uo1YqE7bZyXFvCaG7027sQ5kywYOQW"
    b"fh86BrUfHNmKmFwUkQ0omvTQH/+V1wqqrbmF7p9ByqMSvcrOolu3Du05uBA2mERBap8zdDuGYlG7IUh8uomQOQlCs5SpcOJL"
    b"OHc6EF7hATL76Xvo0MmGnHMVOM6bEjvnpfg7swPOB/mCSqssfeoYCHb9QuBuE4n1b4tRSC8d98vXoGFyD+6f5oATTozDnb6R"
    b"aLZuHt5ZEA6XD3xjEFMKoWQiXc6lkMm7jmLMlmjed41ynpl1PQlrDAb7+fkEazuJ+PfbxPVBJN7IqcJNBmfw6qZmOLVbnuYs"
    b"egX7UZzeLvWHooMmoPyiHz4VhcB1bgrlq3nxx3cvw5nJfNih1gwb0zhYkbQbfmlkgda4GZzsFEv0n1vHRJOcUXjTJM7BfjnX"
    b"gln4WfMO+nLNjK+wFCpLInG7gjJnUxQHAxHqkO7xHA463cI3O2pgfH4U+K4yQDi4CUofnSFzpilAnfQrtk96ETT5P0D3JG0q"
    b"de4mGu2bQYJHrGDMAReczkJQ8foIWMTow+aQYQy8FEWK315B5+5sfNBoBQof5LnWDe4k7+d3dsdSizo5WWD3kXvw07KV3Us/"
    b"Sqi5Cm3O1uQZ+leB0AdDNN4ngxd2+oGqUXn+3D4ZuuvWA8yXNAaRL93s1JzX+GLyF55ERwabuSAVA7W3sKRL03DTnl4UrchF"
    b"B0s+xso2E+s0UVggOwZds9eTK/6XWHjuCX77ujy2wegP5Fkmw8YkRh7l6WCIaTymxy8jEVX/8mT9hMrdbuBiNRFXSJfBdl91"
    b"elP7JP/i2luYdDMADNz92OUqU1z/2xP+xESyCj8dbp64NIzvS0C/fa7E2vMDClx1gIyKcdzQq2KUdlkIhffeQJpWGowMLMJ1"
    b"02+j/+kKMjhhCbEc8xa0NyryPO/0EFvzFrw2eyZEW7kB9+YuU38yDm48bSYXrieTow17YXpMP2rLXee7Rbvhzh4X9NCumeN/"
    b"dhS3okqWOzuxGhunzyF2ga14bdUMtF6ngmm/PCFyXhM8acwHgx9VJG/mBNC4eBKOPf4KQ35WeHLWTHxb6ovPHLS5DOkoTB6t"
    b"Q9dmjeGuKhrTccdFMMWDhwvPMbb70WuQPyeI3MdqojEoC+FBFwBHpODBGm1Of3LAnPo+Yar+0J5+TXnOtMS6YefyKmxLlALl"
    b"gcuQ7aME9rvewXzFfMi/HwtloVfJd2kdonVFgnso+IqptFrAOIWjKHbKHIciDvFTfywh8wx/kGFbKbrjoSUUiRJQwUSoXrYA"
    b"N+87CgdP1+Lz3lt4+Jcc1/IogI0efwYPfC7AwOq14HrmHjjKbcDZkhHQqh2M0efC+cK9jtA1dil03LsLkxyvw+5GcQxwkaDi"
    b"dW5YXiaBQjGfsHfheBj6JYItax6i7e2p+Kg9h8VZRJHZZYVo2iuMt8fkQfjeUbSKSNGlQmdh/4Kj4LH3K7kp0AhRjzrgBpnO"
    b"4h5sgNToe3iAOsJMsUrQjqwDvflWbF7FY+gKCqTlD0fRmPrN5Hb8H7Dyp9g17xS4blRnpUGv8JvBeSyaJEptw1p48ew9/t5y"
    b"1fzwKG/yIboXy3dKclfPclgqFI/uSyjJFpsMDy6GE4fc1KLtveug7644FY+MZCItv6DHaT8u/yNC/U1acJZWLP44UYnOg+Kc"
    b"ZPpUzrFBkWxLd+C5fv6JVSP+fO99Utz3LglObNYEkj1ZgptmdAJSZj8lY9J+4Ty3C3CiR5lTzNfHOe0ZYLytAYyCQvBGjRz/"
    b"XpQgUZmkj5ajMlkFPxhazVqZJHuBqq238Msta6KWkAZx2u/Ym9mR4HHRiknlyiFf7SGM3JpOZ1rzSKRWPDte6A1rl9tTeTVH"
    b"khAszVYsj+C+TRYijtP18YuZEM2lfzmpuRXM/0hzqY5l5PBLOc7qgQA3ZqkhZVHVML2cwb1Ratz0YFkq2S5LN0RokUDHHBAI"
    b"lgSDzuNoo3sedxxQp3NX6tJrehbMY/UIq9kqxelV1psffC0AgS4ydJTHajRyCcewzdfI5HnHsKmwHebUWKCN72l2c7sNOgw9"
    b"BruSXohKaiOdV6+gS0AjjnuwHH72zabwWef/8tW/6wfjkanouj0N90cuw2Uip3gxzSLcQLU0Ny1EDW7uiIb/zlf//P5PMaOm"
    b"EwyDC8j14Fv8hvDJYL9igO2Yr010vAy59mFG1Hen/mWABAhTfo+VT65gb8NsDP48luv4GIa/7mnjakeGLrnGuOOQMXye/Z40"
    b"WHwG37oxMP5ECRmMLccdmadJ/KndEP5mLx+FtkLM6Bret/dHUH9MGUy5dQ5IuzJj87vYDXkxzF7ihg87XfiKIR+YQ0cJFt3+"
    b"gNaqI2Tp2UIMKBUCDXwOeHUXnL9vAL7v4lFjfSVYDigXNS0355rXNeCOkGyIeaJCn9pKgoVLF/b3vcaFLcJsla0+qB/birb3"
    b"vGHXpRF29VMWeCpzkL9wPKe0IgareXOJdG8wiXainF6RJLXV2Ayv2hshZo0H92PqTt4zcSMoNI3ACNmJ1D9xOivVz4DeE6qs"
    b"MkGFzp+qyw7XZjHiOxrqeUlwLW88GJtuwzztj6Td5TGpeCBJFSYzItxbwYs17ZyjelCMu2azEF06kHyOPgGPSTnZYXiDdyTa"
    b"HuubLhP3rYJcSGo/L37MVZR/vBLrVV/gnrRA0ndED7aZxYJL7xD4vc7jr1+sQaTyAqDMbCYsVuIzG/dA1I/MAp32NezzAQlu"
    b"/KjldOuf5TCslYDFzXlg7jUM0eWi8P1Vg/kdBzHq92YOau7UYXb3RlHv+ROpb1QQHHJ9wXwujaM3Nj2CLH4UGj1YAoI+q6Gl"
    b"Upc7LGKLdyd1ooPcGzDN3od7J33BxDxdnFqTB1m+EhASMg++JOYirzcYpPclFAUc+w6TRJ+S1huNZPC1Ms1KVaOu67Uw4eI1"
    b"1lPojFZVanSM5C9zK0d1wpPioe53GRBYLAav3RZij90dds3qDaYzJa67JRp/3Z3IrdL6iO8GBvHVK3Fuf6E2t71tGm4vBxSL"
    b"EOKcPRrBqekgeg1qgM/5eSCtqoI1L+7BzOK7ULxlEZPmRCH+wGJYNT8akt3P4YL7PFp5yQWGH0jRwfeNuOf5T/6slDcw3i2W"
    b"BdqV4IRbvhAwEMPKt3yHPByFcaP64ER/NqjqMyhMa4ecbxloG5KOjzQDUMBnC6x4dx6/SapjzgERakqGYM99B3JieS0GL5Hl"
    b"6OLzMK92Lw3tdmU/brxE2aMNbNklR/6uxkWcTacC56olxBnueMwqrlmiatoYsNt9HrLtpDj9n91kwwjB+c+foZyKHtfUYwe7"
    b"LjvA+G47bDikRUZNVMD4iXmQryJAf1QuhjvWjvhptD+GbuqAeYv4sOnBQwjalAJbZpwjQcuEaKq1FxFLlCUvbjnBjkNabOMz"
    b"H4yLcIT5drZwaqcr1NbNxL60qRj/6yd67tXiftwPhEW6F2BHxkbQrX2Jx0U9QGaNPLGyCka4mgvzuzS5pfIG6HetGMMtFWHy"
    b"VTHwWpmLn07F43wvY5AzyWTDrmvx2HlLXt+oGPAyU2W8cUFslXo5a9T6xOi7ftj1czf4+V4CDTs+Oa+eQQS6FsKTRUEQ+SWQ"
    b"tU2IY2t/6oK15wms+PnH3F0kGWWndxGLgH4Mf/8N/+gBLkkW5Fpl0rHo3DBuPFtDPKI6QaIojLAt8ehdM4rmWSuxkfRsiLL4"
    b"CEp2gRhsvZjUXxGh9kFpZGyvFZbo50J92hSoPvkINlnEMuOGZSD1Zy5LCC5A6aLbJHG+KEzbcBpDBF8yA9kS9Ll6E1Zx19Fc"
    b"TxK79vFw56jXRFRIDmVXFpB31mH4w8OXTVtjDxNXLYfQQTnOUTYId82LJ0GeduzQ9cFCrUIJLoz+Yc8qPflfp2/E4QwFPCb6"
    b"h13pqGVFijJUyUGKHjuyF21c3CFoyzW0lxHC7bIBeFfEmi5c/BGuDJ5lnxQtYZKPH9bpZeJ3zWjULywhmdNPoapeKrl28iNz"
    b"tXeA4CohLla0ALaIPcdLS3rR4b042WrjhQ+0TEF3nyMcGm+F295MgV/GffCyox423b8PJzrkaa7jVGzcVkOCjVfg7bYlOOT9"
    b"Hs5s6ACfUQgnpG6C5oxMPLbUCWf95SyUFOJ2EhGc5zCZ82vOIUopgRhv9xq19gfyvKtCzOffjAY60R+EO2rA9qUQzZ/ZyNMb"
    b"xSeH6WaWuyIEMoSioEJvFhT8eoNvD58kBx1GcwkvgmDOgpm86yJHce60QOaemczfmJmN14o8qIeWHbq8eorfbFdwwewzmvbs"
    b"w/eDRvS0GUHpT3fR2qmb/X7yBcxmuUOeyT28EvKQHKtToppTzrPd45+RMx1y1PtZNCy2CWTDz5vhV7Q4XTuJgXfYfVzrmA5O"
    b"Y6djV6IEXK2/xLzfvGTaJdU4YUYatu1rI+fzT+LuN4rYcLcCZLR6cO9RIS786grkZV3HF3Pvkouq0+jjT9LcQxV58JC2xR1r"
    b"jxP7bz9A448Atc6LIBnzi6Bn3E1ctScIbMe68kfpd4PFp0Vw7lIZ9Icbo3KtCcSRvdDjWMamlj4gZzbnwdbBl6Bj+Ipn9V4C"
    b"+4W6YMPYqeS9oip+SKkAqyv9EHVQH9I8y3BYP5zvPjmCRZ1pgo1+CvREyzF4e+UZVm03gt3JPvDdwpJOvT6NTlt3mBrvj8Az"
    b"VePp7HF63PdtVRD8NBslT36AjY7HoYr/hvjZaqFqaAwkxMph8fM4/uL8ZGhdKsztLHVhCrxOnqD5O9gAjDnZn0Av7Yuw2LyL"
    b"LXH/AheyFGjNrCvQsTcDnUJPwWBEBa4Xeg9XQ3PI5MlDxLMwF+TiRent3kxctuANKDXWMbXatZg1Owwnz/HBLK1mkjSmEpwv"
    b"z4YLAXOx4G0DmTmhD+HdVCp0sA0rlk2mMhu0uCNB3zHm8FI4/pzHXyaXyfRNhbBPYB417FrP874Zwhf11cUw5dHkWaMz732H"
    b"DtwtbIIv+1bB3uZldPlqSdiY7sy5jEE8k7UQnn4NBx2RCPYffPW/+98uCZvRXNKarJCdTRQ2aqOKKoEWCRmY9ZbhLxGD/y9f"
    b"/eP8aus0Psv11ua+3hOBVcVX8E/jMHhNUAPfY+IQ+qUEhPyH4XmNLM3MDGHjZgZDn/MsBI2N+Ee+EzdKfobju0U5PauduC+t"
    b"FTpl42Hcskds68HXEGNfhznrp4FVkAP+qnRDqToVble4FF4kmbB28XXQ+1AE0xZQXvgWTdoTF4uH7LJAvSwJ79xzhtkPdpLx"
    b"U9XJm3mDMLvpGvK2R0BXWgWoF+zlX4qbWTT1HcfkfJshuvkuCxxSn1NGGbal/AbP/OO4WiePzR/9CJ4OjTCnv/VBwPtFPHM9"
    b"IfZMIBTCSxbBndozYO1+HrX87qH800SMmPwSv1tHwZ075WAkfxc2q3K8wmnXwH60DqqdVYYzgVa0TV8dNLZXokXueZ7gjk9s"
    b"0Y8uppASCh0O1/C5oBEcTGnHrcKtuO7xH/ahJQA0Lk0AHZUCtnFsIA6oHQA3nVM4aWw52CpuA0ufM7jf4zvT6I/Anm0ToVci"
    b"HEaXd8O2ODHa0alIzYbbIMrLHM+PGOP7ufLo2feZ3dv/BiMDVVFncxbWBIti5OuJ4LX0ITm4PJ987piK0pviyL37Xeiwdy/L"
    b"evKAWZ0Ww5/JWpzjph9zmjllUndjEfobefKyFqtxPeZ1PK99XTgt8gl/Go1BmZ0VrDrk7/M9v5MPqblgV6tO03MOY9uLGeC6"
    b"yRk+2O8gaQULcU3UWE534AfJTLFma68J00fmIijGtfC7Nz8G4ZxBPm+zCReVWYgrb6/DvetC4HJnEDzJyMdH1gsgW3WA9UuK"
    b"culpT3DroCDfyNuUa/hbp9kd3ARTBH6A1fO7cLDtIi7i2WP6mxcs306Ou/HlDCjJ3uBLuy3lb8+IZi81XZjc0/E0fdZeonpR"
    b"CDYWi9Pua1NYz+Bp3OIuD/vyVajxyGW8uqaEGe8PhYNnX0PKUmH6XHkizLcYiwemxhGPiyko0B6GJfZXYLjRHubJlYNzXD3/"
    b"cKwAJrjd5zeeXYpfXzXA1FPz8MeuMKDLgnDFgixwtSxC87U18Pvle5IoWw077WeD6dpvxGxDAO/tchOiclKZCk/ah4qTOv+u"
    b"QSFypIRB9TUFGnx5LK2LmUg9VXzhUfUL3L79EzqFSeCzOb6QnJMI4kadePjkTejX16EBMW3sZWssXPtdDEWWFL6JboS27Yux"
    b"tyMAkgQdOYPKBaD9r/+l7RjCnB0RGLC0FFqMn2Ihe0a0B43xsvBf7voZiRfnxeGBGYvA/s95fPLbBbqyzOm1cwVst94BbPit"
    b"gNpGx2HYpxpmxVRAtaQ5aVqRyN4mFfPydxdh3KUC3PFKBpzWvccDuZPhQ8kpuse1FMzE1kKMwFg8qqzBRRweQlObk/Rw4wRa"
    b"p30T7g2fgUDdT3D4SiZbvUCOixX4m3tl2kl3zVk0OWzMmS38ghu9jCjZGFD0abUOnSJvQDyf10B801zOqfcYfXinAbmQ67Ay"
    b"X5VMkL/KBjMKYdvrIbgf/gyfvluPKzPmg0fobExa4Ieye/mw2UuJczxti/Hdj5iMpxl5QLMwe+gzX9DyMHj/zEMxvQ6QcBTi"
    b"1rVeJfsjFbjzZ1S5KaHKXNhnIVZU3oTZt1ZjzS8BfCknj9P0fGH/O1Pc91kX7UzE6PnR/aDJnhaVdmniquBu6F7Jx8O75uJ0"
    b"SUn6cZUTz6L0GVxbPQlT1Zwgy/YXTNBOBEx2gGoiwNYfq2THq1JBTDEJFVcFsEnOEtzr0JOQ9hcEY7XDmKSVNregphMlPKRB"
    b"nnGs00sSjd8/Bsn6EfYxQ4neajUE8VFeZF2XDYa5SHHSdw8ylTVBcGX5RxZb0m2OqX144MUQ6ehoQ9HZu5F7LcBZlFzGyC8T"
    b"MbQykFg5jKU6lvtghk4pmIzrYMrd38BeV45qBrayubPuoIEPIx9W3iWDk2tgsl88FFqmYW+kIWi/cIclmpL0+lhZ2pBnze+6"
    b"70dm3dqMK79rov1oIa53kS3IFS+Cn9dVuRq3+5jabIdyIUdJ1KAMPNs0nTv2LRen+Ilxl/0esBcF25lBdRzGXBjNQdY11Iwb"
    b"A7edE8CkH3HuhDys6vmKYpp5OLE8BaJKjoFCnCfwIg/iVRrKjk4MA8W4IDA1zgG3x53wZYMIzUqZzhWuFOW2DM3mjojeAYX7"
    b"fqAfGIVqW11xs4UafWmpAlpP5sKY6kI00g7HO7fCwGOBCjMIH8YNrAS9dn+ELPoAhK9Z8+tzVcj3jW/xlnkpxkk8x0NVudCZ"
    b"nAXWbU04x6QCVLcU4TUjJ3ZcTZ4pKythitQJ6H79BK1DV6Dgggnc8uFafBF6G9jyP5A7ogLPN0XDxzk7Ie3EHbZ9cSR6silo"
    b"ucWDLTz5FRQ8zfDCK1F6dVwRee6lQh88ugiT4z6RP7srIHhwNGlybiCaYpVQuU0GPaS24KS/783KxoFKbTkKB7WDva8gNuw6"
    b"goumz4V+SztMLDBEv4xFWHXWG5YWXkTdXj/inX+ZWfQfBc818WjnpEQNDZrwjrAIru9aBRM3kr/8pote6olgMNT8Nwb3QNlN"
    b"AzpD+RRI+WUS3/IAfDpTgIlE/WQ7JxXAc11XfBVcRC4p54H6GXHwU/HCUWbn0WdoBn2gcgPWLW0gsePCmZHwdRA3OMcWNwUz"
    b"290u+CM1Hy+GXoGzqRkwb8tX8nHkFSQVZEKt7CgacLcJT7kUse9zxWZ/68hDN1NhLn3teVJ5xZKdlKM8l+BeUqIegcee8WHm"
    b"9B/kQX86W/ntB7Fux7+5OIQ98bpPFF4bm+9uqyRm6lNwQFiERqgtZD+fJ+MzIxEqXqIPff0N6HpJHOJkOBST/UAsuAxUcFeg"
    b"y794sM2FY+Bm9XPYtewuTBrjSreFlmOnnCvW680AH5sGbA6MhNW6Ktz/4at/n18pfFbDAc1WvHHYk4nqatDvOSq4JU8Qwnsf"
    b"Qu3kOPhv/e+Z/+x/dwtbYoaRIOa4JbPed9p4MT4KD5Xdx5SwUmxoncqff3QIFPYFw/M3v2FulwbxvvgQQt4eR1MBf0irv4KN"
    b"3wrJBclyxk1+BwoD0Wh45Rxrt38HMz8wlA4Thr16yrhp7gJWWViNDwdNOV7FTTBWE6FfLYTwvvZrNI+RhKJBQe5BgSj9pipL"
    b"5V2L0VLnCE7uX8uk9jaQX4tO4W2RdDQOksWmskmw1j8AV7YcgtazAI/f3wN5Fwq0Qgrs1BzRZTLH65rVCdvvfID7Jh1sqacM"
    b"Fyo3nWhycjD2ay6brleC6tpNeOyROojWZ2MPU4TlzwNI/QxdOk5RmnNq3sro7+tQdSwKbSLS8N55TfaP/vfM/9X/FlfYD6vV"
    b"pYS2HlBUlVKREFRUlPo72f9zCUu8E/qfm5uWlJjXln3eu/b/xxjhf4+ZL6Qg+/8AuibWyg=="
)
