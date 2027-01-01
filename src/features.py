import cv2
import numpy as np


def shape(cnt, eps=0.01):
    p0 = float(cv2.arcLength(cnt, True))
    c = cv2.approxPolyDP(cnt, eps * p0, True) if p0 > 0 else cnt
    a = float(cv2.contourArea(c))
    p = float(cv2.arcLength(c, True))
    x, y, w, h = cv2.boundingRect(cnt)
    ecc = 0.0
    if len(cnt) >= 5:
        _, (ma, MA), _ = cv2.fitEllipse(cnt)
        if MA > 0:
            ecc = float(np.sqrt(max(0.0, 1 - (ma / MA) ** 2)))
    return dict(
        area=a,
        perimeter=p,
        circularity=4 * np.pi * a / (p * p) if p > 0 else 0.0,
        aspect=max(w, h) / max(1.0, min(w, h)),
        rectangularity=a / max(1.0, w * h),
        eccentricity=ecc,
    )


def contours_of(b):
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(cs)


def leaf_measure(b):
    cs = contours_of(b)
    if not cs:
        return None, None
    c = max(cs, key=cv2.contourArea)
    return shape(c), c
