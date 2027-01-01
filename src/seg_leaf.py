import cv2
import numpy as np
from config import LEAF_S_MIN, LEAF_EXG_OFF, LEAF_CLOSE, LEAF_SOLIDITY, LEAF_HULL_ITER
from src.preprocess import to_hsv, exg, otsu
from src.morphology import close_op, fill_holes, largest_cc


def leaf_mask(bgr):
    s = to_hsv(bgr)[..., 1]
    e = exg(bgr)
    m = ((e > max(otsu(e), LEAF_EXG_OFF)) & (s > LEAF_S_MIN)).astype(np.uint8) * 255
    m = largest_cc(fill_holes(close_op(m, LEAF_CLOSE)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return m
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    ha = cv2.contourArea(hull)
    if ha > 0 and cv2.contourArea(c) / ha < LEAF_SOLIDITY:
        hi = np.zeros_like(m)
        cv2.drawContours(hi, [hull], -1, 255, -1)
        grow = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=LEAF_HULL_ITER)
        k = cv2.bitwise_and(hi, grow)
        k = largest_cc(fill_holes(close_op(k, LEAF_CLOSE)))
        if int((k > 0).sum()) > 0:
            return k
    return m
