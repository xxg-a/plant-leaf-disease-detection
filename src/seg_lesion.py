import cv2
import numpy as np
from config import (LESION_H_MAX, LESION_S_MIN, LESION_V_MIN, LESION_V_MAX,
                    LESION_DARK_V, LESION_LAB_A, LESION_RGB_D,
                    KMEANS_K, KMEANS_A_MIN, LESION_EDGE,
                    OPEN_K, CLOSE_K, MIN_AREA, BIG_AREA, MIN_CIRC, MAX_ASPECT)
from src.preprocess import to_hsv, to_lab
from src.morphology import clean
from src.features import contours_of, shape


def hsv_candidate(bgr, h_max=LESION_H_MAX, s_min=LESION_S_MIN,
                  v_min=LESION_V_MIN, v_max=LESION_V_MAX, dark_v=LESION_DARK_V):
    h, s, v = cv2.split(to_hsv(bgr))
    brown = (h <= h_max) & (s >= s_min) & (v >= v_min) & (v <= v_max)
    dark = (v < dark_v) & (h <= h_max) & (s >= s_min // 2)
    return (brown | dark).astype(np.uint8) * 255


def lab_candidate(bgr, a_min=LESION_LAB_A):
    return (to_lab(bgr)[..., 1] >= a_min).astype(np.uint8) * 255


def rgb_candidate(bgr, d=LESION_RGB_D):
    b, g, r = cv2.split(bgr.astype(np.int16))
    return (((r - g) > d) & ((r - b) > d)).astype(np.uint8) * 255


def kmeans_mask(bgr, leaf, k=KMEANS_K, a_min=KMEANS_A_MIN):
    ab = to_lab(bgr)[..., 1:].reshape(-1, 2).astype(np.float32)
    sel = leaf.reshape(-1) > 0
    px = ab[sel]
    if len(px) < k * 10:
        return np.zeros(bgr.shape[:2], np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lb, ctr = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    hit = np.where(ctr[:, 0] >= a_min)[0]
    out = np.zeros(bgr.shape[:2], np.uint8)
    if len(hit):
        out.reshape(-1)[sel] = np.isin(lb.ravel(), hit).astype(np.uint8) * 255
    return out


def lesion_mask(bgr, leaf, method='hsv', ok=OPEN_K, ck=CLOSE_K,
                h_max=LESION_H_MAX, s_min=LESION_S_MIN,
                v_min=LESION_V_MIN, v_max=LESION_V_MAX,
                dark_v=LESION_DARK_V, a_min=LESION_LAB_A, rgb_d=LESION_RGB_D,
                k=KMEANS_K, km_a=KMEANS_A_MIN, edge=LESION_EDGE):
    if method == 'kmeans':
        m = kmeans_mask(bgr, leaf, k, km_a)
    elif method == 'lab':
        m = lab_candidate(bgr, a_min)
    elif method == 'rgb':
        m = rgb_candidate(bgr, rgb_d)
    else:
        m = hsv_candidate(bgr, h_max, s_min, v_min, v_max, dark_v)
    if edge:
        leaf = cv2.erode(leaf, np.ones((3, 3), np.uint8), iterations=edge)
    return clean(cv2.bitwise_and(m, leaf), ok, ck)


def filter_spots(mask, min_area=MIN_AREA, min_circ=MIN_CIRC,
                 max_aspect=MAX_ASPECT, big_area=BIG_AREA):
    keep = []
    for c in contours_of(mask):
        f = shape(c)
        if f['area'] < min_area:
            continue
        if f['area'] < big_area and (f['circularity'] < min_circ or f['aspect'] > max_aspect):
            continue
        keep.append((c, f))
    out = np.zeros_like(mask)
    for c, _ in keep:
        cv2.drawContours(out, [c], -1, 255, -1)
    return out, keep
