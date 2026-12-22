"""SMART WELD 1.5.5.3. Experimental search regions, in original pixel axes."""
import cv2
import numpy as np
import WeldRegion

DEFAULT_MARGIN = 15  # percentage of local full width, on EACH side


def smooth(a, sigma):
    size = int(round(4 * sigma)) * 2 + 1
    return cv2.GaussianBlur(np.ascontiguousarray(a, dtype=float).reshape(-1, a.shape[-1]),
                            (size, 1), sigma, borderType=cv2.BORDER_REFLECT).reshape(a.shape)


def refine(image, x, center, spans, blur=14, threshold=1.0):
    field = cv2.GaussianBlur(image, (0, 0), blur, sigmaY=blur * .7)
    grad = np.gradient(field, axis=0)
    borders = []
    valid = np.ones(len(x), bool)
    for sign, (start, end) in zip((1, -1), spans):
        rows = np.clip(np.rint(center + np.arange(start, end)[:, None]).astype(int),
                       0, len(image) - 1)
        scores = sign * grad[rows, x]
        pos = rows[scores.argmax(0), np.arange(len(x))]
        pad = np.pad(pos, 5, mode="edge")
        median = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
        ok = (abs(pos - median) < (end - start) * .31) & (scores.max(0) > threshold)
        valid &= ok
        borders.append(smooth(np.where(ok, pos, median), 1.6))
    return *borders, valid


def band(u, lo, hi):
    return u, (lo + hi) / 2, (hi - lo) / 2


def stems(profile):
    return [(int(l), int(r)) for l, r in WeldRegion.runs(profile) if 120 < r-l < 460]


def elbow(p, a):
    """Two projected arcs, or two provisional search boxes at a socket."""
    level = a.max() * .77
    top = stems(a[:120].mean(0) < level)
    left = stems(a[:, :140].mean(1) < level)
    bottom = stems(a[-100:].mean(0) < level)
    if top:
        l, r = top[0]
        cx, d = (l + r)//2, r-l
        signal = smooth(p[:, cx-52:cx+52].mean(1), 7)
        peaks = np.flatnonzero((signal > np.roll(signal, 1)) &
                               (signal >= np.roll(signal, -1)))
        peaks = peaks[(peaks > 50) & (peaks < len(p)-50)]
        candidates = []
        for u in peaks:
            for v in peaks:
                if max(40, d*.15) < v-u < d*.65:
                    valley = signal[u:v].min()
                    score = min(signal[u], signal[v])-valley
                    if score > 30:
                        candidates.append((score, u, v))
        if not candidates:
            return []
        _, u, v = max(candidates)
        x = np.arange(cx-int(d*.43), cx+int(d*.43), 3)
        pair = []
        for y, sign in ((u, -1), (v, 1)):
            center = y-sign*((x-cx)/(d*.43))**2*(v-u)*.29
            lo, hi, _ = refine(p, x, center, [(-54,-4),(4,54)], 6)
            pair.append((lo, hi))
        good = pair[1][0]-pair[0][1] > 5
        i,j = max(WeldRegion.runs(good), key=lambda t:t[1]-t[0], default=(0,0))
        if j-i < 12:
            return []
        return [band(x[i:j], lo[i:j], hi[i:j]) for lo,hi in pair]
    if left and bottom:
        result = []
        for vertical, (l,r) in enumerate((left[0],bottom[0])):
            b = a.T[:,::-1] if vertical else a
            q = p.T[:,::-1] if vertical else p
            c, d = (l+r)//2, r-l
            if c < d or c+d > len(b):
                return []
            width = (b[c-d:c+d] < level).sum(0)
            rise = np.flatnonzero(smooth(width,9) > d*1.14)
            if not len(rise):
                return []
            step = rise[0]
            avg = smooth(q[c-d//5:c+d//5].mean(0), 2)
            signal = smooth(avg,14)-avg
            sub = np.arange(step+int(.38*d), min(len(avg),step+int(1.02*d)))
            if not sub.size or signal[sub].max() < 5:
                return []
            gap = sub[np.argmax(signal[sub])]
            if vertical:
                x = np.linspace(c-.42*d,c+.42*d,41)
                lo,hi = len(a)-1-gap,len(a)-1-step
            else:
                x = np.linspace(step,gap,41)
                lo,hi = c-.42*d,c+.42*d
            result.append(band(x,np.full_like(x,lo),np.full_like(x,hi)))
        return result
    return []


def locate(raw, photo, overview):
    """Seed from native GV. Refine in a fixed overview independent of viewer settings."""
    seed = WeldRegion.locate(raw,photo)
    if not seed:
        return None, "Надёжная полоса не найдена. Выделите ROI."
    vertical, tracks = seed
    src = raw.T if vertical else raw
    h,w = src.shape
    if w < h or w > 4*h or h < 180 or not np.isfinite(src).all():
        return seed, "Геометрия требует ручной проверки."
    n = round(w*1000/h)
    a = cv2.resize(src.astype('f'),(n,1000),interpolation=cv2.INTER_AREA)
    if photo == "MONOCHROME2":
        a = a.max()-a
    a -= a.min()
    if a.max() <= 0:
        return None, "Нет перепада GV."
    p = overview(raw,photo)
    p = cv2.resize(p.T if vertical else p,(n,1000),interpolation=cv2.INTER_AREA).astype('f')
    def restore(groups, flip, reason):
        output = []
        for x,y,r in groups:
            if flip:
                y = 999-y
            output.append((x*(w-1)/(n-1),y*(h-1)/999,r*(h-1)/999))
        return (vertical,output),reason

    if (a > .77*a.max()).mean() > .66 and (len(tracks)>1 or np.ptp(tracks[0][0])<.85*w):
        groups = elbow(p[::-1],a[::-1])
        if groups:
            return restore(groups,True,"Сложная геометрия. Проверьте обе зоны.")
        return None,"Не удалось отделить шов от детали. Задайте ROI."
    if len(tracks)!=1:
        return seed,"Несколько проекций. Проверьте вручную."
    u,v,_ = tracks[0]
    x = np.arange(max(0,round(u[0]*n/w)), min(n,round(u[-1]*n/w)),14)
    if len(x)<12:
        return seed,"Слишком короткий участок."
    y = np.interp(x,u*n/w,v*1000/h)
    wide = np.ptp(u)>.9*w and abs(float(np.median(a[:70])-np.median(a[-70:])))>.38*a.max()
    flip = bool(wide and np.median(a[:70])>np.median(a[-70:]))
    if flip:
        p,y = p[::-1],999-y
    reason = ""
    if wide:
        _,hi,ok = refine(p,x,y,[(-147,-40),(75,166)],14,.65)
        g = np.gradient(cv2.GaussianBlur(p,(0,0),12),axis=0)
        offsets = np.arange(-295,-158)
        rows = np.clip(np.rint(hi+offsets[:,None]).astype(int),0,999)
        score = g[rows,x]-.00023*(offsets[:,None]+235)**2
        lo = hi + offsets[smooth(score,10).argmax(0)]
        ok = ((lo >= 0) & (g[lo.round().astype(int).clip(0,999),x]>.60)
              & (g[hi.round().astype(int),x]<-1))
        lo = smooth(lo,5)
        # Keep a continuous outer envelope. A dark patch near the frame edge
        # can otherwise pull the ridge inward, excluding a part of the weld.
        envelope = np.min(np.lib.stride_tricks.sliding_window_view(
            np.pad(lo,14,mode="edge"),29),axis=1)
        lo = np.minimum(lo, smooth(envelope,4)+10)
        if lo.min() < 38:
            reason = "Шов у края. Включена вся краевая полоса."
            lo = np.where(lo<65,0,lo*np.clip((lo-65)/30,0,1))
    else:
        lo,hi,ok = refine(p,x,y,[(-116,-22),(18,109)])
        lo,hi = smooth(lo,3),smooth(hi,3)
    if np.min(hi-lo)<8 or not np.isfinite(hi-lo).all():
        return None,"Границы пересеклись. Задайте ROI."
    if ok.mean()<.75 or np.ptp(x)<.5*n:
        reason = "Слабые границы. Проверьте контур." + (" Край включён." if reason else "")
    if x[0]==0 and x[-1]>=n-15:
        x[-1]=n-1
    return restore([band(x,lo,hi)],flip,reason)
