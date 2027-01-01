import os
import sys
import json
import itertools
import argparse
from multiprocessing import Pool, cpu_count

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

import config as C
from src.preprocess import imread, normalize
from src.seg_leaf import leaf_mask
from src.seg_lesion import lesion_mask, filter_spots
from src.features import leaf_measure
from src.evaluate import binary_metrics
from experiments import list_files, TH

OUT = os.path.join(ROOT, 'results', 'best_params.json')


def _prep(a):
    cls, f = a
    n = normalize(imread(f))
    leaf = leaf_mask(n)
    lm = leaf_measure(leaf)[0]
    return (cls, f, n, leaf, lm['area'] if lm else 0.0)


def ratios(items, method, **kw):
    return np.array([int((filter_spots(lesion_mask(n, leaf, method, **kw))[0] > 0).sum()) / max(la, 1.0)
                     for _, _, n, leaf, la in items])


def score(items, method, th=TH, **kw):
    truth = np.array([0 if 'healthy' in it[0] else 1 for it in items])
    return binary_metrics(truth, (ratios(items, method, **kw) >= th).astype(int))


def best_th(r, truth, ths):
    cand = sorted(((binary_metrics(truth, (r >= t).astype(int))['balanced_acc'],
                    binary_metrics(truth, (r >= t).astype(int))['kappa'], t)
                   for t in ths), reverse=True)
    return float(cand[0][2])


def grid_of(method):
    g = C.GRID[method]
    keys = list(g.keys())
    for combo in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, combo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per', type=int, default=60)
    ap.add_argument('--jobs', type=int, default=min(8, cpu_count()))
    ap.add_argument('--methods', default=','.join(C.GRID.keys()))
    ap.add_argument('--data', help='dataset root containing train/ and val/')
    args = ap.parse_args()

    if args.data:
        C.DATA_ROOT = os.path.abspath(os.path.expanduser(args.data))
    pairs = list_files(args.per, splits=('train',))
    with Pool(args.jobs) as p:
        items = p.map(_prep, pairs, chunksize=8)
    print('标定样本 %d 张' % len(items))

    truth = np.array([0 if 'healthy' in it[0] else 1 for it in items])
    ths = [round(x, 3) for x in np.arange(0.01, 0.21, 0.01)]
    best = {}
    for m in args.methods.split(','):
        cands = []
        for kw in grid_of(m):
            b = score(items, m, **kw)
            cands.append((b['balanced_acc'], b['kappa'], kw))
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        kw = cands[0][2]
        th = best_th(ratios(items, m, **kw), truth, ths)
        kw['th'] = th
        b = score(items, m, th, **{k: v for k, v in kw.items() if k != 'th'})
        best[m] = kw
        base = score(items, m)
        print('%-8s 组合%3d  默认 平衡Acc=%.4f → 标定后 平衡Acc=%.4f Kappa=%.4f F1=%.4f 阈值%.2f  %s'
              % (m, len(cands), base['balanced_acc'], b['balanced_acc'], b['kappa'], b['f1'], th,
                 json.dumps({k: v for k, v in kw.items() if k != 'th'}, ensure_ascii=False)))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(best, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', OUT)


if __name__ == '__main__':
    main()
