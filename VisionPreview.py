"""Experimental display filter for RedUsersLab. Never use the output as raw GV."""
import cv2
import numpy as np

def vision_preview(raw, photo, base, strength=0.65):
    """base: uint8 view, same pixel grid as the native image, no extra inversion."""
    if raw.ndim != 2 or raw.shape!=base.shape or base.dtype!=np.uint8:
        raise ValueError("Check base view and original frame dimensions")
    if photo not in ('MONOCHROME1','MONOCHROME2'):
        raise ValueError('Monochrome images only')
    def gauss(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def average(x,r):
        for _ in range(3):
            x=cv2.blur(x,(2*r+1,2*r+1))
        return x
    # Work in native units. Local noise estimate limits the gain in flat regions.
    a=raw.astype(np.float32)
    if photo=='MONOCHROME1':a=-a
    hp=np.abs(a-gauss(a,0.95))
    noise=cv2.blur(np.minimum(hp,cv2.blur(hp,(19,19))*2.5),(19,19))*1.5
    noise=np.maximum(noise, max(1e-5,float(np.median(noise))*.3))
    fine=gauss(a,1.05)
    mid=gauss(a,2.1)
    detail=fine-mid
    weight=cv2.blur(detail*detail,(5,5))
    smooth=mid+detail*(0.20+0.80*weight/(weight+0.5*noise**2))
    small=smooth-average(smooth,9)
    large=smooth-average(smooth,34)
    def scale(band,r,threshold):
        scatter=average(np.abs(band),r)
        return band/np.maximum(scatter*1.65,threshold*(noise+average(np.abs(detail),13)*1.6))
    local=0.58*scale(small,11,3.8)+0.42*scale(large,28,6.2)
    target=128+111*np.tanh(local*.88)
    alpha=float(np.clip(strength,0,1))
    return cv2.addWeighted(base,1-alpha,target,alpha,0,dtype=cv2.CV_8U)

def preview_pair(raw, photo):
    """Return PRO and enhanced views before screen rotation or reflection."""
    import DefectVision as dv
    settings = dict(dv.DEFAULT_SETTINGS)
    keys = ('mode', 'gamma', 'shift', 'width', 'sharp', 'noise', 'local')
    settings.update(zip(keys, dv.PROFILES["PRO"]))
    base = dv.process_image(raw, photo, dv.robust_limits(raw), settings)
    return base, vision_preview(raw, photo, base)


def _pro_tile(a, base):
    """Native GV, already adjusted for display polarity. Local statistics only."""
    def blur(x, r):
        return cv2.blur(x, (2*r+1, 2*r+1))

    def gauss(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    # Estimate noise from a small high-pass residual, clipping large steps.
    g = gauss(a, 0.92)
    hp = a - g
    absolute = np.abs(hp)
    sigma = 1.60 * blur(np.minimum(absolute, 2.5 * blur(absolute, 7)), 9)
    np.maximum(sigma, 1.e-5, out=sigma)
    # Coherent responses and strong isolated extrema get less smoothing.
    band = g - gauss(a, 2.8)
    coherent = np.sqrt(blur(band * band, 2)) / sigma
    protect = np.clip((coherent - .65) * 1.25, 0, 1)
    protect = np.maximum(protect, np.clip((absolute/sigma - 2.5) * .75, 0, 1))
    fine = band + hp * (.01 + .20 * protect)
    clean = g + hp * (.01 + .15 * protect)
    middle = blur(blur(clean, 6), 6)
    broad = blur(blur(clean, 23), 23)

    def gain(x, radius, floor):
        scale = np.maximum(floor * sigma, 1.9 * blur(np.abs(x), radius))
        return np.tanh(x / scale)

    # Bound the high frequency correction separately from the broad contrast.
    response = (.26 * gain(fine, 8, 2.9)
                + .42 * gain(clean - middle, 10, 4.3)
                + .32 * gain(middle - broad, 22, 6.0))
    smooth = gauss(base, .95)
    neutral = base + np.clip(smooth - base, -16, 16) * (1 - protect)
    soft = gauss(response, 2.45)
    mask = np.maximum(gauss(protect, 1.2), np.clip((np.abs(soft)-.12)*2, 0, 1))
    refined = soft + .66 * mask * (gauss(response, .85) - soft)
    refined += .14 * protect * (response - refined)
    return np.clip(.34 * neutral + .66 * 127.5 + 136 * refined, 0, 255)


def vision_pro(raw, photo, base, strength=.65, negative=False, tile=768):
    """Bound intermediate buffers with overlapping tiles; return a display-only copy."""
    if raw.ndim != 2 or raw.shape != base.shape or base.dtype != np.uint8:
        raise ValueError("Неверные размеры кадра VISION PRO")
    if photo not in ("MONOCHROME1", "MONOCHROME2") or tile < 1:
        raise ValueError("Неверная фотометрия или размер блока")
    alpha = float(np.clip(strength, 0, 1))
    if not alpha or raw.min() == raw.max():
        return base.copy()
    invert = (photo == "MONOCHROME1") != bool(negative)
    h, w = raw.shape
    out = np.empty_like(base)
    # Largest support: two box filters (46) + local scale (22) + guard (<24).
    pad = 112
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            l, t = max(0, x-pad), max(0, y-pad)
            r, b = min(w, x+tile), min(h, y+tile)
            area = np.s_[t:b+pad, l:r+pad]
            a = raw[area].astype(np.float32)
            if invert:
                a *= -1
            base32 = base[area].astype(np.float32)
            target = _pro_tile(a, base32)
            core = np.s_[y-t:b-t, x-l:r-l]
            out[y:b, x:r] = cv2.addWeighted(base32[core], 1-alpha,
                                             target[core], alpha, 0, dtype=cv2.CV_8U)
    return out
