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
