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


def _pro_tile(a, base, clarity):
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
    # Experimental clarity pass. Use coherent GV gradients to gate a bounded
    # detail correction. Do not apply a global sharpening kernel to the grain.
    target = .34 * neutral + .66 * 127.5 + 136 * refined
    if not clarity:
        return np.clip(target, 0, 255)
    grad = gauss(a, 1.35)
    dx = cv2.Sobel(grad, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(grad, cv2.CV_32F, 0, 1, scale=.125)
    ratio = cv2.magnitude(dx, dy) / sigma
    edge = gauss(np.clip((ratio - .50) * 1.5, 0, 1), .95)
    delta = gauss(response, .76) - gauss(refined, 2.1)
    correction = 20 * np.tanh(delta * 3.5) * edge
    # Retain headroom around high-contrast boundaries.
    return np.clip(target + correction, 0, 255)


def vision_pro(raw, photo, base, strength=.65, negative=False, tile=768, clarity=True):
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
            target = _pro_tile(a, base32, clarity)
            core = np.s_[y-t:b-t, x-l:r-l]
            out[y:b, x:r] = cv2.addWeighted(base32[core], 1-alpha,
                                             target[core], alpha, 0, dtype=cv2.CV_8U)
    return out

# Local experimental MLP, trained on frames from 1365, 1463 and 1644.
# No labels, no classification. The central 3x3 neighbourhood is excluded.
from functools import lru_cache


@lru_cache(maxsize=1)
def _weights():
    import base64
    import hashlib
    binary = base64.b64decode(_MODEL, validate=True)
    if hashlib.sha256(binary).hexdigest() != "087c8f51383f1e976f33480315a6ea48878c542d861b9701d454e88d61ecd3af":
        raise ValueError("Повреждены веса AI VISION")
    data = np.frombuffer(binary, dtype="<f4")
    start = 0
    layers = []
    for rows, cols in ((40,32),(1,32),(32,16),(1,16),(16,1),(1,1)):
        end = start + rows*cols
        layers.append(data[start:end].reshape(rows,cols))
        start = end
    return tuple(layers)


def _predict(a):
    w, b, v, c, u, d = _weights()
    padded = np.pad(a, 3, mode="reflect")
    pred = np.empty_like(a)
    h, width = a.shape
    for top in range(0,h,32):
        stop = min(top+32,h)
        x = np.stack([padded[top+i:stop+i,j:j+width]
                      for i in range(7) for j in range(7)
                      if max(abs(i-3),abs(j-3))>1], axis=-1).reshape(-1,40)
        mean = x.mean(axis=1,keepdims=True)
        x -= mean
        scale = np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1.)
        x /= scale
        for weight, bias in ((w,b),(v,c)):
            x = cv2.gemm(x,weight,1,None,0)
            x += bias
            np.maximum(x,0,out=x)
        residual = cv2.gemm(x,u,1,None,0) + d
        pred[top:stop] = (mean+scale*residual).reshape(-1,width)
    return pred


def ai_vision(raw, photo, base, strength=.65, negative=False):
    """D applies a bounded learned correction to the original (A) display."""
    out = vision_pro(raw, photo, base, strength, negative, clarity=False)
    return _apply_ai(out, raw, photo, strength, negative)


def _apply_ai(out, raw, photo, strength, negative):
    if strength <= 0 or raw.min() == raw.max():
        return out
    amount = 16.0 * min(1.0, float(strength)/.65)
    if (photo == "MONOCHROME1") == bool(negative):
        amount = -amount
    h,w = raw.shape
    for y in range(0,h,512):
        for x in range(0,w,768):
            t,l = max(0,y-24),max(0,x-24)
            r,b = min(w,x+768),min(h,y+512)
            a = raw[t:b+24,l:r+24].astype('f')
            diff = cv2.GaussianBlur(a,(0,0),2.65) - _predict(a)
            sigma = cv2.blur(np.abs(a-cv2.GaussianBlur(a,(0,0),.92)),(21,21))*1.6
            delta = amount*np.tanh(cv2.GaussianBlur(diff,(0,0),.72)/(sigma*1.35+1))
            dst = out[y:b,x:r]
            dst[:] = np.clip(np.rint(dst+delta[y-t:b-t,x-l:r-l]),0,255).astype('uint8')
    return out


# Packed float32 coefficients, no external model file required.
_MODEL = (
    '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'
    'r36tvacKJj7G2Jo8'
)


def hybrid_layers(raw, photo, base, overview, strength=.65, negative=False):
    # Reuse A to produce D exactly as in ai_vision. Only work on display copies.
    a = vision_pro(raw, photo, base, strength, negative, clarity=False)
    d = _apply_ai(a.copy(), raw, photo, strength, negative)
    fine = cv2.subtract(d, a, dtype=cv2.CV_16S).astype(np.int8)
    # Match the preview: sigma 9, radius 36, half-sample symmetric padding.
    kernel = cv2.getGaussianKernel(73, 9.0, cv2.CV_64F)
    broad = np.empty(a.shape, np.float32)
    for y in range(0, len(a), 256):
        start, stop = max(0, y-36), min(len(a), y+292)
        block = cv2.subtract(overview[start:stop], a[start:stop], dtype=cv2.CV_32F)
        vertical = cv2.filter2D(block, cv2.CV_64F, kernel,
                                borderType=cv2.BORDER_REFLECT).astype(np.float32)
        broad[y:y+256] = cv2.filter2D(vertical[y-start:y-start+256], cv2.CV_64F,
                                      kernel.T, borderType=cv2.BORDER_REFLECT)
    return a, broad, fine


def mix_hybrid(layers, long_gain=120, fine_gain=125):
    a, broad, fine = layers
    out = np.empty_like(a)
    for start in range(0, len(a), 256):
        rows = slice(start, start+256)
        work = broad[rows].astype(np.float64)
        work *= long_gain / 100.0
        work += a[rows]
        work += (fine_gain / 100.0) * fine[rows]
        np.rint(work, out=work)
        out[rows] = np.clip(work, 0, 255)
    return out
