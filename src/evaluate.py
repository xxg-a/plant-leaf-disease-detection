import numpy as np


def pixel_metrics(pred, gt):
    p, g = pred > 0, gt > 0
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g).sum())
    n = max(tp + fp + fn + tn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / float(n * n)
    return dict(
        iou=tp / max(tp + fp + fn, 1),
        dice=2 * tp / max(2 * tp + fp + fn, 1),
        precision=prec, recall=rec, f1=f1,
        accuracy=acc,
        specificity=tn / max(tn + fp, 1),
        kappa=(acc - pe) / max(1 - pe, 1e-9),
    )


def ratio_error(pred, gt):
    d = np.asarray(pred, float) - np.asarray(gt, float)
    return dict(rmse=float(np.sqrt((d ** 2).mean())),
                mae=float(np.abs(d).mean()),
                bias=float(d.mean()),
                max_abs=float(np.abs(d).max()))


def binary_metrics(y_true, y_pred):
    t = np.asarray(y_true, int)
    p = np.asarray(y_pred, int)
    tp = int(((t == 1) & (p == 1)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    tn = int(((t == 0) & (p == 0)).sum())
    n = max(tp + fp + fn + tn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / n
    spec = tn / max(tn + fp, 1)
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / float(n * n)
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, n=n,
                accuracy=acc, precision=prec, recall=rec,
                specificity=spec, f1=f1,
                balanced_acc=(rec + spec) / 2,
                mcc=(tp * tn - fp * fn) / max(den ** 0.5, 1e-9),
                kappa=(acc - pe) / max(1 - pe, 1e-9))
