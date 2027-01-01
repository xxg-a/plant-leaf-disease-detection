import numpy as np
from config import GRADE, MIN_LEAF_COVERAGE


def grade(ratio):
    for t, name in GRADE:
        if ratio < t:
            return name
    return GRADE[-1][1]


def assess(leaf_area, lesion_area, feats, image_area=0):
    fs = [x[1] if isinstance(x, tuple) else x for x in feats]
    r = float(lesion_area) / max(leaf_area, 1.0)
    coverage = float(leaf_area) / max(float(image_area), 1.0) if image_area else 1.0
    valid = leaf_area > 0 and coverage >= MIN_LEAF_COVERAGE
    if leaf_area <= 0:
        warning = 'segmentation failed: no leaf detected'
    elif coverage < MIN_LEAF_COVERAGE:
        warning = 'segmentation warning: leaf coverage is only %.2f%%' % (coverage * 100)
    else:
        warning = ''
    return dict(
        leaf_area=float(leaf_area),
        lesion_area=float(lesion_area),
        ratio=r,
        level=grade(r),
        count=len(fs),
        mean_circ=float(np.mean([f['circularity'] for f in fs])) if fs else 0.0,
        mean_area=float(np.mean([f['area'] for f in fs])) if fs else 0.0,
        leaf_coverage=coverage,
        valid=valid,
        warning=warning,
    )
