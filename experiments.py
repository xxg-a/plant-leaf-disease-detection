import os
import sys
import csv
import time
import glob
import argparse
from multiprocessing import Pool, cpu_count

import json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

import config as C
from src.preprocess import imread, normalize
from src.seg_leaf import leaf_mask
from src.seg_lesion import lesion_mask, filter_spots
from src.features import leaf_measure
from src.evaluate import binary_metrics, pixel_metrics

METHODS = ('hsv', 'lab', 'rgb', 'kmeans')
TH = 0.05
GT_DIR = 'dataset/gt_masks'
BEST, THS = {}, {}
_p = os.path.join(ROOT, 'results', 'best_params.json')
if os.path.exists(_p):
    for _m, _v in json.load(open(_p, encoding='utf-8')).items():
        _v = dict(_v)
        THS[_m] = _v.pop('th', TH)
        BEST[_m] = _v


def detect(path, method, **kw):
    n = normalize(imread(path))
    leaf = leaf_mask(n)
    lm = leaf_measure(leaf)[0]
    la = lm['area'] if lm else 0.0
    m, _ = filter_spots(lesion_mask(n, leaf, method, **kw))
    a = int((m > 0).sum())
    return la, a, a / max(la, 1.0)


def _job(a):
    return detect(a[0], a[1], **a[2])


def list_files(per=0, classes=None, splits=('train', 'val')):
    classes = classes or C.CLASSES
    out = []
    for split in splits:
        for c in classes:
            d = os.path.join(ROOT, C.DATA_ROOT, split, c)
            fs = sorted(glob.glob(os.path.join(d, '*')))
            if per and len(fs) > per:
                step = len(fs) / float(per)
                fs = [fs[int(i * step)] for i in range(per)]
            out += [(c, f) for f in fs]
    return out


def compare(pairs, methods, jobs):
    t0 = time.time()
    out = {}
    for m in methods:
        kw = BEST.get(m, {})
        args = [(f, m, kw) for _, f in pairs]
        if jobs > 1:
            with Pool(jobs) as p:
                out[m] = p.map(_job, args, chunksize=16)
        else:
            out[m] = [_job(a) for a in args]
    return out, time.time() - t0


def summarize(pairs, res, elapsed):
    rows, agg = [], {}
    cls = [c for c, _ in pairs]
    truth = [0 if 'healthy' in c else 1 for c in cls]
    for m in res:
        r = np.array([x[2] for x in res[m]])
        pred = (r >= THS.get(m, TH)).astype(int)
        b = binary_metrics(truth, pred)
        b['ms'] = elapsed / max(len(res[m]) * len(res), 1e-9) * 1000
        agg[m] = b
        for c in sorted(set(cls)):
            idx = [i for i, x in enumerate(cls) if x == c]
            rr = r[idx]
            rows.append(dict(method=m, cls=c, n=len(idx),
                             mean_ratio=round(float(rr.mean()) * 100, 3),
                             std_ratio=round(float(rr.std()) * 100, 3),
                             detect_rate=round(float((rr >= THS.get(m, TH)).mean()) * 100, 2)))
    return rows, agg


def agreement(pairs, methods):
    ref = methods[0]
    acc = {m: [] for m in methods[1:]}
    for _, f in pairs:
        n = normalize(imread(f))
        leaf = leaf_mask(n)
        ms = {m: filter_spots(lesion_mask(n, leaf, m, **BEST.get(m, {})))[0] for m in methods}
        for m in methods[1:]:
            acc[m].append(pixel_metrics(ms[m], ms[ref]))
    return {m: {k: round(float(np.mean([d[k] for d in v])), 4)
                for k in v[0]} for m, v in acc.items()}


def pixel_eval():
    rows = []
    for png in sorted(glob.glob(os.path.join(ROOT, GT_DIR, '*', '*.png'))):
        cls = os.path.basename(os.path.dirname(png))
        stem = os.path.splitext(os.path.basename(png))[0]
        src = None
        for split in ('train', 'val'):
            for ext in ('.jpg', '.JPG', '.jpeg', '.JPEG'):
                p = os.path.join(ROOT, C.DATA_ROOT, split, cls, stem + ext)
                if os.path.exists(p):
                    src = p
                    break
            if src:
                break
        if not src:
            continue
        gt = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        n = normalize(imread(src))
        leaf = leaf_mask(n)
        lm = leaf_measure(leaf)[0]
        la = lm['area'] if lm else 0.0
        for m in METHODS:
            mk, _ = filter_spots(lesion_mask(n, leaf, m, **BEST.get(m, {})))
            d = pixel_metrics(mk, gt)
            d.update(method=m, cls=cls, file=stem,
                     pred_ratio=round(int((mk > 0).sum()) / max(la, 1.0), 4),
                     gt_ratio=round(int((gt > 0).sum()) / max(la, 1.0), 4))
            rows.append(d)
    return rows


def save_csv(path, rows, header=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    keys = header or list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8-sig') as fp:
        w = csv.DictWriter(fp, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('saved', path)


def save_bar(agg, rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    ms = list(agg.keys())
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    keys = ['accuracy', 'f1', 'balanced_acc', 'kappa']
    for i, k in enumerate(keys):
        v = [agg[m][k] for m in ms]
        bars = ax[i].bar(ms, v, color=['#4C72B0', '#DD8452', '#55A868', '#C44E52'])
        ax[i].set_ylim(0, 1.05)
        ax[i].set_title(k)
        for b, x in zip(bars, v):
            ax[i].text(b.get_x() + b.get_width() / 2, x + 0.02, '%.3f' % x, ha='center', fontsize=9)
    fig.suptitle('颜色空间分割方法对比（各方法阈值已独立标定）')
    plt.tight_layout()
    plt.savefig(out + '_metrics.png', dpi=110)
    plt.close()

    clss = sorted(set(r['cls'] for r in rows))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    w = 0.2
    for i, m in enumerate(ms):
        v = [next(r['mean_ratio'] for r in rows if r['cls'] == c and r['method'] == m) for c in clss]
        ax.bar(np.arange(len(clss)) + i * w - 0.3, v, w, label=m)
    ax.set_xticks(np.arange(len(clss)))
    ax.set_xticklabels([c.replace('___', '\n') for c in clss], fontsize=8)
    ax.set_ylabel('平均感染率 %')
    ax.legend()
    ax.set_title('各类别平均感染率')
    plt.tight_layout()
    plt.savefig(out + '_ratio.png', dpi=110)
    plt.close()
    print('saved figures', out + '_*.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per', type=int, default=100)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--all-classes', action='store_true')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--jobs', type=int, default=min(8, cpu_count()))
    ap.add_argument('--pixel', action='store_true')
    ap.add_argument('--agree', type=int, default=0)
    ap.add_argument('--split', default='val')
    ap.add_argument('--data', help='dataset root containing train/ and val/')
    args = ap.parse_args()

    if args.data:
        C.DATA_ROOT = os.path.abspath(os.path.expanduser(args.data))
    methods = tuple(args.methods.split(','))
    classes = None
    if args.all_classes:
        d = os.path.join(ROOT, C.DATA_ROOT, 'train')
        classes = sorted(os.listdir(d))
    splits = ('train', 'val') if args.split == 'all' else (args.split,)
    pairs = list_files(0 if args.full else args.per, classes, splits)
    print('images %d  methods %s  jobs %d' % (len(pairs), methods, args.jobs))

    tag = 'all38' if args.all_classes else 'main'
    res, el = compare(pairs, methods, args.jobs)
    rows, agg = summarize(pairs, res, el)
    save_csv(os.path.join(ROOT, 'results', 'metrics_by_class_%s.csv' % tag), rows,
             ['method', 'cls', 'n', 'mean_ratio', 'std_ratio', 'detect_rate'])
    agg_rows = [dict(method=m, **{k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in agg[m].items()}) for m in methods]
    save_csv(os.path.join(ROOT, 'results', 'metrics_methods.csv'), agg_rows,
             ['method', 'tp', 'fp', 'fn', 'tn', 'n', 'accuracy', 'precision',
              'recall', 'specificity', 'f1', 'balanced_acc', 'mcc', 'kappa', 'ms'])
    save_bar(agg, rows, os.path.join(ROOT, 'results', 'figures', 'colorspace'))

    print('\n%-8s %8s %8s %8s %8s %8s %8s %8s %8s'
          % ('method', 'acc', 'prec', 'recall', 'spec', 'F1', 'balAcc', 'MCC', 'kappa'))
    for m in methods:
        b = agg[m]
        print('%-8s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f'
              % (m, b['accuracy'], b['precision'], b['recall'], b['specificity'],
                 b['f1'], b['balanced_acc'], b['mcc'], b['kappa']))
    print('\n%-8s %10s' % ('method', 'ms/img'))
    for m in methods:
        print('%-8s %10.2f' % (m, agg[m]['ms']))

    if args.agree:
        sub = list_files(args.agree, splits=splits)
        ag = agreement(sub, methods)
        save_csv(os.path.join(ROOT, 'results', 'metrics_agreement.csv'),
                 [dict(method=m, **ag[m]) for m in ag],
                 ['method', 'iou', 'dice', 'precision', 'recall', 'f1'])
        print('\n以 %s 为参考的掩膜一致性:' % methods[0])
        for m in ag:
            print('%-8s IoU=%.4f Dice=%.4f' % (m, ag[m]['iou'], ag[m]['dice']))

    if args.pixel:
        rows = pixel_eval()
        if rows:
            save_csv(os.path.join(ROOT, 'results', 'metrics_pixel.csv'), rows,
                     ['method', 'cls', 'file', 'iou', 'dice', 'precision', 'recall', 'f1', 'pred_ratio', 'gt_ratio'])
            print('\n像素级评测 (n=%d 图):' % (len(rows) // len(methods)))
            for m in methods:
                sub = [r for r in rows if r['method'] == m]
                print('%-8s IoU=%.4f Dice=%.4f Prec=%.4f Rec=%.4f' % (
                    m, np.mean([r['iou'] for r in sub]), np.mean([r['dice'] for r in sub]),
                    np.mean([r['precision'] for r in sub]), np.mean([r['recall'] for r in sub])))
        else:
            print('未找到 GT 掩膜，先运行 python src/annotate.py 标注')


if __name__ == '__main__':
    main()
