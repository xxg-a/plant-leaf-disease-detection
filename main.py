import os
import sys
import csv
import time
import argparse
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

import config as C
from src.preprocess import imread, normalize
from src.seg_leaf import leaf_mask
from src.seg_lesion import lesion_mask, filter_spots
from src.severity import assess
from src.features import leaf_measure, contours_of
from src.disease import DISPLAY_NAMES, load_classifier, train_classifier, evaluate_classifier

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def run(path, method='hsv', wb=None, classifier=None, **kw):
    wb = C.USE_WB if wb is None else wb
    bgr = imread(path)
    if bgr is None or bgr.size == 0:
        raise ValueError('cannot read image: %s' % path)
    n = normalize(bgr, wb=wb)
    leaf = leaf_mask(n)
    lm = leaf_measure(leaf)[0]
    leaf_area = lm['area'] if lm else 0.0
    m = lesion_mask(n, leaf, method, **kw)
    m2, feats = filter_spots(m)
    r = assess(leaf_area, int((m2 > 0).sum()), feats,
               image_area=bgr.shape[0] * bgr.shape[1])
    result = dict(path=path, img=bgr, leaf=leaf, mask=m2, feats=feats, res=r)
    if classifier is not None:
        r['disease'] = classifier.predict(result)
    return result


def overlay(bgr, lesion, leaf):
    o = bgr.copy()
    for c in contours_of(leaf):
        cv2.drawContours(o, [c], -1, (0, 200, 0), 2)
    for c in contours_of(lesion):
        cv2.drawContours(o, [c], -1, (0, 0, 255), 2)
    return o


def annotated_image(result):
    """Overlay contours and an ASCII banner; safe for Chinese Windows paths."""
    bgr, leaf, mask, r = (result['img'], result['leaf'],
                          result['mask'], result['res'])
    image = overlay(bgr, mask, leaf)
    lines = [
        'Leaf area: %.0f px' % r['leaf_area'],
        'Lesion area: %.0f px' % r['lesion_area'],
        'Infection: %.2f%%' % (r['ratio'] * 100),
        'Spots: %d' % r['count'],
    ]
    disease = r.get('disease')
    if disease:
        lines.append('Disease: %s (%.1f%%)' % (
            disease['label'], disease['confidence'] * 100))
    if not r['valid']:
        lines.append('WARNING: ' + r['warning'])
    line_height, pad = 24, 10
    panel_height = line_height * len(lines) + pad * 2
    panel = np.full((panel_height, image.shape[1], 3), 28, dtype=np.uint8)
    for i, text in enumerate(lines):
        color = (0, 0, 255) if not r['valid'] else (255, 255, 255)
        cv2.putText(panel, text, (pad, pad + line_height * (i + 1) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return cv2.vconcat([image, panel])


def save_png(path, image):
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise IOError('cannot encode image: %s' % path)
    encoded.tofile(path)
    return path


def list_classes(data_root, split='train'):
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        return []
    return sorted(name for name in os.listdir(split_dir)
                  if os.path.isdir(os.path.join(split_dir, name)))


def samples(data_root=None, per=4, split='train', all_classes=False):
    data_root = data_root or C.DATA_ROOT
    classes = list_classes(data_root, split) if all_classes else list(C.CLASSES)
    out = []
    for class_name in classes:
        class_dir = os.path.join(data_root, split, class_name)
        files = sorted(
            os.path.join(class_dir, name) for name in os.listdir(class_dir)
            if name.lower().endswith(IMAGE_EXTS)
        ) if os.path.isdir(class_dir) else []
        out += [(class_name, path) for path in files[:per]]
    return out


def print_samples(data_root, split='train', all_classes=False):
    classes = list_classes(data_root, split) if all_classes else list(C.CLASSES)
    print('data root: %s' % data_root)
    print('split: %s' % split)
    if not classes:
        print('No classes found. Check the data path and split name.')
        return
    for class_name in classes:
        class_dir = os.path.join(data_root, split, class_name)
        count = sum(name.lower().endswith(IMAGE_EXTS) for name in os.listdir(class_dir)) \
            if os.path.isdir(class_dir) else 0
        print('%-36s %d images' % (class_name, count))


def save_figure(items, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    if not items:
        raise ValueError('no valid samples to plot')
    n = len(items)
    fig, ax = plt.subplots(n, 3, figsize=(10, 3.2 * n))
    if n == 1:
        ax = np.array([ax])
    for i, it in enumerate(items):
        ov = overlay(it['img'], it['mask'], it['leaf'])
        r = it['res']
        ax[i][0].imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        ax[i][0].set_title('%s' % os.path.basename(it['path'])[:20], fontsize=9)
        ax[i][1].imshow(it['leaf'], cmap='gray')
        ax[i][1].set_title('leaf mask  %.0f px' % r['leaf_area'], fontsize=9)
        ax[i][2].imshow(it['mask'], cmap='gray')
        ax[i][2].set_title('lesion  %.2f%%  %s' % (r['ratio'] * 100, r['level']), fontsize=9)
        for j in range(3):
            ax[i][j].axis('off')
    plt.tight_layout()
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=110)
    plt.close()
    return out


def print_result(result):
    r = result['res']
    status = 'OK' if r['valid'] else 'SEGMENTATION FAILED'
    disease_text = ''
    disease = r.get('disease')
    if disease:
        disease_text = ' disease=%s(%.1f%%)' % (
            disease['label'], disease['confidence'] * 100)
    print('%s | leaf=%d lesion=%d ratio=%.2f%% level=%s spots=%d circ=%.2f%s [%s]'
          % (os.path.basename(result['path']), r['leaf_area'], r['lesion_area'],
             r['ratio'] * 100, r['level'], r['count'], r['mean_circ'],
             disease_text, status))
    if r['warning']:
        print('WARNING: %s' % r['warning'])


def run_batch(args, data_root, classifier=None):
    selected = samples(data_root, args.batch, args.split, args.all_classes)
    if not selected:
        raise SystemExit('No images found under %s\\%s' % (data_root, args.split))
    rows, valid_ratios, grades = [], [], Counter()
    failures, invalid_segmentation, t0 = 0, 0, time.time()
    save_dir = os.path.abspath(args.save_dir) if args.save_dir else None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for index, (class_name, path) in enumerate(selected, 1):
        try:
            result = run(path, args.method, wb=not args.no_wb, classifier=classifier)
            r = result['res']
            disease = r.get('disease', {'label': 'unknown', 'confidence': 0.0})
            status = 'ok' if r['valid'] else 'segmentation_failed'
            if not r['valid']:
                invalid_segmentation += 1
            rows.append([class_name, os.path.basename(path), r['leaf_area'],
                         r['lesion_area'], round(r['ratio'] * 100, 3),
                         r['level'], r['count'], round(r['mean_circ'], 4),
                         disease['label'], round(disease['confidence'], 4),
                         round(r['leaf_coverage'], 5), status, r['warning']])
            if r['valid']:
                valid_ratios.append(r['ratio'])
                grades[r['level']] += 1
            if save_dir:
                name = '%s__%s.png' % (class_name, os.path.splitext(os.path.basename(path))[0])
                save_png(os.path.join(save_dir, name), annotated_image(result))
        except Exception as exc:
            failures += 1
            rows.append([class_name, os.path.basename(path), '', '', '', '', '', '',
                         'unknown', '', '', 'error', str(exc)])
        print('[%d/%d] %s' % (index, len(selected), os.path.basename(path)), flush=True)
    csv_path = os.path.abspath(args.csv)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.writer(fp)
        writer.writerow(['class', 'file', 'leaf_area', 'lesion_area', 'ratio%',
                         'level', 'spots', 'mean_circ', 'disease', 'confidence',
                         'leaf_coverage', 'status', 'warning'])
        writer.writerows(rows)
    elapsed = time.time() - t0
    print('\nFinished: %d success, %d failed, %d segmentation warnings, %.1fs -> %s'
          % (len(selected) - failures, failures, invalid_segmentation, elapsed, csv_path))
    if valid_ratios:
        print('Valid images: %d, mean infection: %.2f%%, grades: %s'
              % (len(valid_ratios), 100 * float(np.mean(valid_ratios)), dict(grades)))
    if save_dir:
        print('Annotated images -> %s' % save_dir)


def main():
    ap = argparse.ArgumentParser(description='Plant leaf lesion, severity and disease analysis')
    ap.add_argument('--image', help='single image path')
    ap.add_argument('--data', help='dataset root containing train/ and val/')
    ap.add_argument('--method', default='hsv', choices=['hsv', 'lab', 'rgb', 'kmeans'])
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--all-classes', action='store_true', help='discover all class folders')
    ap.add_argument('--list-classes', action='store_true', help='list dataset classes and counts')
    ap.add_argument('--demo', action='store_true', help='save comparison figure')
    ap.add_argument('--batch', type=int, default=0, help='sample N images per class')
    ap.add_argument('--csv', default=os.path.join(ROOT, 'results', 'batch_results.csv'))
    ap.add_argument('--save', help='save annotated single-image result as PNG')
    ap.add_argument('--save-dir', help='save annotated PNGs during batch processing')
    ap.add_argument('--no-wb', action='store_true', help='disable white balance')
    ap.add_argument('--train-classifier', action='store_true', help='train disease classifier and exit')
    ap.add_argument('--evaluate-classifier', action='store_true', help='evaluate disease model on validation split')
    ap.add_argument('--per-class', type=int, default=300, help='training/evaluation images per class; 0 uses all')
    ap.add_argument('--model', default=C.DISEASE_MODEL_PATH, help='disease model path')
    ap.add_argument('--classify', action='store_true', help='predict healthy/early blight/late blight')
    args = ap.parse_args()

    data_root = os.path.abspath(os.path.expanduser(args.data)) if args.data else C.DATA_ROOT
    if args.list_classes:
        print_samples(data_root, args.split, args.all_classes)
        return
    if args.train_classifier:
        metadata = train_classifier(data_root, args.split, args.per_class, args.model)
        print('Disease model saved -> %s' % metadata['model_path'])
        print('Training samples: %s, skipped: %d' % (metadata['class_counts'], metadata['skipped']))
        return
    if args.evaluate_classifier:
        evaluate_classifier(data_root, args.split, args.per_class, args.model)
        return
    if not args.image and not args.demo and not args.batch:
        if len(sys.argv) == 1:
            import runpy
            runpy.run_path(os.path.join(ROOT, 'src', 'gui_app.py'), run_name='__main__')
        else:
            ap.print_help()
            print('\nCurrent data root: %s' % data_root)
        return

    classifier = None
    if args.classify:
        classifier = load_classifier(args.model)
        if classifier is None:
            raise SystemExit('Train the disease model first with --train-classifier')

    if args.image:
        try:
            result = run(args.image, args.method, wb=not args.no_wb, classifier=classifier)
        except Exception as exc:
            raise SystemExit('Image analysis failed: %s' % exc)
        print_result(result)
        if args.save:
            print('Annotated image -> %s' % save_png(args.save, annotated_image(result)))

    if args.demo:
        selected = samples(data_root, 2, args.split, args.all_classes)
        items = []
        for _, path in selected:
            try:
                items.append(run(path, args.method, wb=not args.no_wb, classifier=classifier))
            except Exception as exc:
                print('Skipped %s: %s' % (path, exc))
        out = save_figure(items, os.path.join(ROOT, 'results', 'figures', 'demo.png'))
        print('saved', out)
        for item in items:
            print_result(item)

    if args.batch:
        if args.batch < 1:
            raise SystemExit('--batch must be at least 1')
        run_batch(args, data_root, classifier)


if __name__ == '__main__':
    main()
