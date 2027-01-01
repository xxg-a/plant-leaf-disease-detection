import cv2
import numpy as np


def kernel(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def open_op(b, k):
    return cv2.morphologyEx(b, cv2.MORPH_OPEN, kernel(k)) if k > 0 else b


def close_op(b, k):
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, kernel(k)) if k > 0 else b


def clean(b, ok=3, ck=5):
    return close_op(open_op(b, ok), ck)


def fill_holes(b):
    ff = b.copy()
    m = np.zeros((b.shape[0] + 2, b.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, m, (0, 0), 255)
    return cv2.bitwise_or(b, cv2.bitwise_not(ff))


def largest_cc(b):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    if n <= 1:
        return b
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == i).astype(np.uint8) * 255
