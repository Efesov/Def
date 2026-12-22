"""RedUsersLab SMART MAX. Display only. The detector samples are never modified.
The fixed basis coefficients were fitted to a display reference, not defect labels.
01 and 02 use the preview pipelines with monotonic highlight compression.
"""

import numpy as np
import cv2 as c

MODES = (17, 18)
NAMES = ("SMART MAX 01", "SMART MAX 02")

wb = np.array(
    [
        68.90405184600813,
        -23.532122410194322,
        36.33417751207375,
        105.64892740434136,
        91.7388316016904,
        30.687949272209607,
        214.39496145504813,
        -70.89046875092654,
        -413.95514844913174,
        125.09355945294983,
        -8.45805062234458,
        73.35052836670961,
        -518.5191182272894,
        -320.1109942155963,
        184.9166870495746,
        93.18227687577378,
        22.011923881545705,
        24.708735291316046,
        33.00050908550905,
        -0.3526162490223039,
        -60.69578193561151,
        52.7204560172615,
        60.35948797540231,
        58.598236354723035,
        -18.802434362001648,
        29.95180062144538,
        -30.62230017831272,
    ]
)
wc = np.array(
    [
        102.86037494293278,
        -58.86246462113908,
        -351.51713901920533,
        334.35648219843205,
        -210.67455626835797,
        111.46590370786593,
        -11.739205365664503,
        -225.11369175041827,
        194.0194928753915,
        207.14766716084418,
        -504.1748568921279,
        47.79098562637761,
        -12.291957894745329,
        -164.83045249732928,
        968.7086084383216,
        474.8431325214526,
        481.48236608263227,
        -123.68242862347773,
        14.203378318734265,
        -294.9890365369249,
        113.89138364934156,
        125.10107357054038,
        -106.13171517635642,
        -37.11009138609143,
        11.007746256594569,
        -58.919430003548584,
        -1379.1160089688947,
        -1766.9767130284351,
        -329.8080486186066,
        201.1372857915898,
        -19.156395395217274,
        171.39365219125224,
        -504.121354810138,
        -399.9454401316664,
        -478.69915127365226,
        38.91571623954437,
        -12.709438440079815,
        477.5862859737078,
        1425.217275014617,
        403.87482903886587,
        95.8616474439572,
        -240.09393761762303,
        22.552864651499856,
        298.54071920183753,
        272.9364692379529,
        -437.89268467252816,
        850.7091255897403,
        -6.036915917369338,
        7.992238908476843,
        -320.7984795858787,
        -209.1080477553676,
        287.70294155589056,
        298.7110866430539,
        18.367492692183202,
        3.0655747012288366,
        -183.6068635216542,
        87.79111892768147,
        526.3370676432917,
        -466.26132620130903,
        -29.284979374022388,
        3.6079931596293027,
        75.40181432199306,
        6.3641924899249975,
        695.8876864987773,
        31.359847373005834,
        24.156233047455785,
        -7.429055050345151,
        -37.97492796576051,
        -305.6848589788327,
        -0.622443742573609,
        -43.51944594915029,
        -77.62705250263443,
        -158.26149225286824,
        31.559920098297166,
        3.96062342830983,
        999.1363484083283,
        -298.08960090883227,
        -70.18558129885918,
        -365.8697276504863,
        134.59985160414442,
        102.43018596408346,
        -48.07720684416853,
        13.54721766467726,
        -453.59236927879164,
        636.2099442244482,
        43.89053093673097,
        -370.38418273893706,
        -441.0197647453882,
        40.02989774441688,
        22.17457653024135,
        -5.500835276545827,
        492.64571813425766,
        -457.34067325631395,
        -18.958726571584013,
        -98.63134188181049,
        91.3768803445192,
        -10.694327081047742,
        5.084897713841051,
        4.217673363545645,
        -91.78471300602135,
        151.08149214876573,
        -21.352445604248,
        407.3325337677102,
        441.68941933405273,
        -30.25716582118504,
        2.675665479873921,
        -1.9433089620080415,
        -131.215237757008,
        -103.73137639622011,
        8.144305271272486,
        -444.54330195230665,
        -456.70746588427846,
        13.634125348640152,
        3.0795036730689946,
        4.020194196173939,
        272.88838534511706,
        69.39622752216067,
        -18.977391751113867,
    ]
)


def clip(a):
    return np.rint(a.clip(0, 255)).astype("uint8")


def bl(a, s):
    n = max(1, min(int(s / 6), min(a.shape)))
    return c.resize(
        c.GaussianBlur(
            c.resize(a, None, fx=1 / n, fy=1 / n, interpolation=c.INTER_AREA),
            (0, 0),
            s / n,
        ),
        a.shape[::-1],
        interpolation=c.INTER_CUBIC,
    )


def feats(a):
    yield a
    yield a * a
    for s in [3, 20, 45, 95, 160]:
        mean = bl(a, s)
        v = a - mean
        yield v
        yield v * a
        yield v / (1.1 - mean)
        yield np.tanh(v * 6)
        yield v / (1.08 - a)


def base(a):
    z = 54 + sum(v * f for v, f in zip(wb, feats(a)))
    samples = z[a > 0.01]
    h = np.percentile(samples, 99.9) if samples.size else 255.0
    # Negative slopes in the shoulder would reverse detail in bright metal.
    shoulder = 0.8 * (h - 212) if h > 212 else 43.0
    u = z + np.clip((a - bl(a, 5)) * 170, -13, 13)
    u = np.where(u > 212, 212 + 43 * np.tanh((u - 212) / max(1.0, shoulder)), u)
    avg = c.blur(a, (21, 225))
    j = np.clip(142 * (a - avg) + 210 * (a - bl(a, 7)), -21, 52) * np.clip(
        (a - 0.2) * 4, 0, 1
    )
    return clip(u + j * np.clip((245 - u) / 50, 0, 1))


def norm(x):
    return 1 - x.astype("f") / x.max()


def layers(a):
    yield a
    yield a * a
    for s in [5, 13, 24, 45, 95]:
        for vert in [True, False]:
            n = int(s * 3) * 2 + 1
            m = c.GaussianBlur(a, (1, n) if vert else (n, 1), s)
            v = a - m
            yield v
            yield v * a
            yield v * m
            yield np.tanh(v * 9)
            yield np.tanh(v * 30)
            yield v / (1.09 - m)
    for s in [2, 6, 14, 30, 55, 105, 185]:
        m = bl(a, s)
        v = a - m
        yield v
        yield v * a
        yield np.tanh(v * 6)
        yield np.tanh(v * 22)
        yield np.tanh(v * 62)
        yield v / (1.1 - m)
        yield v / (1.08 - a)
        yield np.clip(v * 20, -1, 1) * m


def tuned(a):
    return 54 + sum(v * f for v, f in zip(wc, layers(a)))


def estimate(x):
    a = norm(x)
    keep = a > 0.002
    if not keep.any():
        return clip(255 * (a - a.min()) / max(1e-12, float(np.ptp(a)))), True
    bg = 1 - keep.mean()
    # strength depends on amount of open field, and metal width
    q = np.clip((0.72 - bg) / 0.54, 0, 1)
    if bg > 0.55 and np.median(keep.mean(1)) > 0.15:
        return clip(tuned(a)), True
    b = base(a).astype("f")
    smooth = bl(a, 1.1)
    high = smooth - bl(a, 5)
    mid = bl(a, 5) - bl(a, 25)
    low = bl(a, 25) - bl(a, 78)
    noise = bl(abs(a - smooth), 8)
    local = bl(abs(high), 22) + 0.3 * bl(abs(mid), 45)
    main = bl(b, 10)
    dev = b - main
    m = bl(b, 42)
    center, width = np.percentile(m[keep], [50, 88])
    gain = np.clip(66 / max(width - center, 1), 0.85, 1.65)
    # adapt base tone, preserving physical background
    active = bl(keep.astype("f"), 14).clip(0, 1)
    broad = (110 + (m - center) * gain - m) * active
    b += q * (broad + np.clip((main - m) * 0.35, -16, 16) + 0.16 * dev)
    # suppress noisy grain in flat areas
    b += 0.41 * (bl(b, 0.95) - b) * np.clip(1 - abs(high) * 10, 0.15, 1)
    # independent local gain, avoid overshoot on large steps
    damp = 1 / (1 + local * 16 + noise * 6)
    add = (480 * high + 320 * mid + 110 * low) * damp
    add += q * (235 * high + 105 * mid) * damp
    add = 38 * np.tanh(add / 38)
    b += add * np.clip((245 - b) / 46, 0, 1) * np.clip((b - 15) / 38, 0, 1)
    return clip(b), False


def smart(raw, base):
    q = raw.astype("f")
    a = base.astype("f")
    valid = (q < 0.995 * q.max()) & (q > 0)
    sample = valid[::4, ::4]
    if not sample.any():
        return base.copy()
    vals = q[::4, ::4][sample]
    lo, hi = np.percentile(vals, [2, 98])
    grain = abs(q - bl(q, 0.95))
    sig = max(1, np.median(grain[::4, ::4][sample]) / 0.67449)
    noise = bl(np.minimum(grain, 3.8 * sig), 10)
    vis = a - bl(a, 1.4)
    grain8 = np.median(abs(vis)[::4, ::4][sample]) / 0.67449
    clean = np.clip((grain8 - 1) / 7, 0.12, 0.83)
    micro = np.clip(1.3 - 0.061 * grain8, 0.74, 1.22)
    wide = np.clip(0.75 + 0.074 * grain8, 0.84, 1.31)
    # orientation from local gradient tensor
    h, w = q.shape
    sub = c.resize(q, (w // 3, h // 3), interpolation=c.INTER_AREA)
    sm = bl(sub, 1.3)
    gy, gx = np.gradient(sm)
    dx = bl(gx * gx - gy * gy, 6)
    dy = bl(2 * gx * gy, 6)
    coherence = np.hypot(dx, dy) / (bl(gx * gx + gy * gy, 6) + (0.10 * sig) ** 2)
    ang = 0.5 * np.arctan2(dy, dx)
    band = bl(sub, 5.6) - sm
    y, x = np.indices(sub.shape, dtype="f")
    local = band.copy()
    for t in (2, 4, 6):
        for j in (t, -t):
            local += c.remap(
                band,
                x + j * np.sin(ang),
                y - j * np.cos(ang),
                c.INTER_LINEAR,
                borderMode=c.BORDER_REFLECT_101,
            )
    slow = c.resize(local / 7 * coherence**0.65, (w, h), interpolation=c.INTER_CUBIC)
    # local microcontrast, restrained when fine components disagree across scales
    z = bl(q, 1.05)
    hp = bl(q, 4.2) - z
    strength = np.maximum(noise, 0.35 * sig)
    # sign flips near +/- pi/2. take tensor angle after interpolation
    tc = c.resize(np.cos(2 * ang), (w, h))
    ts = c.resize(np.sin(2 * ang), (w, h))
    theta = 0.5 * np.arctan2(ts, tc)
    tx = -np.sin(theta)
    ty = np.cos(theta)
    yy, xx = np.indices(a.shape, dtype="f")
    tang = -z
    for t in (3.0, -3.0, 6.0, -6.0):
        tang += 0.25 * c.remap(
            z, xx + t * tx, yy + t * ty, c.INTER_LINEAR, borderMode=c.BORDER_REFLECT_101
        )
    blend = 0.51 * c.resize(coherence, (w, h))
    hp = hp * (1 - blend) + blend * tang
    coh = bl(hp, 1.45)
    trust = bl(np.clip((abs(coh) / (strength + 22) - 0.35) / 1.05, 0, 1), 1.2)
    trust *= 1 - 0.83 * clean
    high = 34 * micro * np.tanh(hp / (strength * 2.4 + 105)) * (0.17 + 0.83 * trust)
    mid = 18 * wide * np.tanh(slow / (strength * 2.1 + 90))
    damp = 1 / (1 + (bl(abs(hp), 8) / (0.013 * (hi - lo) + 125)) ** 2)
    den = np.clip(clean * 0.62 + bl(abs(vis), 7) / 17, 0.12, 0.88)
    out = a - den * vis * (1 - 0.33 * trust)
    delta = (mid + high) * damp * np.clip(noise / 15, 0, 1)
    # compress added contrast before endpoints
    room = np.where(delta > 0, 255 - out, out)
    out += np.minimum(1, room / 70) * delta
    out = np.minimum(np.maximum(out, np.minimum(a, 1)), np.maximum(a, 254))
    return clip(out)


def detail(q, a):

    z = bl(q, 1.05)
    hp = (c.GaussianBlur(z, (27, 1), 4) - z) * 0.68 + (bl(q, 3.8) - z) * 0.32
    # lower gain near hard edges
    g = bl(np.abs(hp), 7)
    u = hp * (0.085 * 45000 / q.max()) / (1 + (g / 350) ** 2)
    v = 44 * np.tanh(u / 44) * (0.52 + 0.48 * np.minimum(1, abs(hp) / 265))
    return clip(a + v * np.clip(np.minimum(a, 255 - a) / 45, 0, 1))


def revised(q, a, f, s):
    grain = bl(abs(a - bl(a, 1.4)), 10)
    weight = np.clip((grain - 3.1) / 5, 0, 1)
    # favor detail over structural gain. Transfer only broad changes in noisy frames
    coarse = bl(s - a, 8)
    z = bl(q, 1.05)
    hp = (c.GaussianBlur(z, (27, 1), 4) - z) * 0.68 + (bl(q, 3.8) - z) * 0.32
    variability = bl(abs(hp), 9)
    significance = abs(hp) / (variability + 20)
    gate = np.clip((significance - 0.65) / 2.6, 0, 1)
    fine = (f - a) * (0.63 + 0.55 * gate) * (1 - 0.83 * weight)
    w = bl(np.clip((grain - 1.6) / 3.1, 0, 1), 16)
    out = a + fine + w * coarse * 1.04 + weight * 0.76 * (bl(a, 1.25) - a)
    return clip(np.minimum(np.maximum(out, np.minimum(a, 1)), np.maximum(a, 254)))


def planes(raw, photo):
    if raw.ndim != 2 or min(raw.shape) < 16:
        raise ValueError("SMART MAX рассчитан на одиночные кадры от 16×16.")
    q = raw[::-1].astype("f")
    if not np.isfinite(q).all():
        raise ValueError("Некорректные значения GV")
    if photo == "MONOCHROME2":
        q = q.max() - q
    elif photo != "MONOCHROME1":
        raise ValueError("Требуется монохромный кадр")
    if q.min() < 0:
        q -= q.min()
    if q.max() == q.min():
        flat = np.full(q.shape, 127, np.uint8)
        return flat, flat
    a, sparse = estimate(q)
    b = a.astype("f")
    if not sparse:
        d = b - bl(b, 1.05)
        std = bl(abs(d), 6)
        b = clip(
            b
            - d
            * np.clip((std - 3) / 10, 0, 0.8)
            * np.clip(1 - abs(d) / (std * 4 + 1), 0.2, 1)
        ).astype("f")
    first = smart(q, b)
    second = revised(q, b, detail(q, b).astype("f"), first.astype("f"))
    return np.ascontiguousarray(first[::-1]), np.ascontiguousarray(second[::-1])


def render(raw, photo, mode, strength, settings, make_base):
    if not strength or not supported(raw):
        return make_base()
    cache = settings.get("_vision_cache")
    pair = (
        cache.get(raw, ("smart160", photo), lambda: planes(raw, photo))
        if cache is not None
        else planes(raw, photo)
    )
    out = pair[MODES.index(mode)]
    if settings.get("negative", False):
        out = c.bitwise_not(out)
    if strength >= 100:
        return out.copy()
    return c.addWeighted(make_base(), 1 - strength / 100, out, strength / 100, 0)


def supported(raw):
    return raw.ndim == 2 and min(raw.shape) >= 16 and raw.max() != raw.min()
