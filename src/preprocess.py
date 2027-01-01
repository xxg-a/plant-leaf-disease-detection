import cv2
import numpy as np
from config import GAUSS_KSIZE, GAUSS_SIGMA, MEDIAN_KSIZE


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    cv2.imencode('.png', img)[1].tofile(str(path))


def denoise(bgr, mode='gauss'):
    if mode == 'median':
        return cv2.medianBlur(bgr, MEDIAN_KSIZE)
    if mode == 'gauss':
        return cv2.GaussianBlur(bgr, (GAUSS_KSIZE, GAUSS_KSIZE), GAUSS_SIGMA)
    return bgr


def white_balance(bgr):
    f = bgr.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    f = f * (m.mean() / np.maximum(m, 1e-6))
    return np.clip(f, 0, 255).astype(np.uint8)


def normalize(bgr, mode='gauss', wb=True):
    if wb:
        bgr = white_balance(bgr)
    return denoise(bgr, mode)


def to_hsv(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def to_lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)


def exg(bgr):
    b, g, r = cv2.split(bgr.astype(np.int16))
    return 2 * g - r - b


def otsu(x):
    x8 = np.clip(x + 128, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(x8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) - 128.0
