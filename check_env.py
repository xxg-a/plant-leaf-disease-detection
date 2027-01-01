"""Runtime environment and dataset checker for the leaf disease project."""

import os
import sys
import argparse
import importlib
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
REQUIRED_MODULES = ('cv2', 'numpy', 'PIL', 'matplotlib', 'skimage', 'sklearn', 'joblib', 'tkinter')


def count_images(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(name.lower().endswith(IMAGE_EXTS) for name in os.listdir(folder))


def first_image(data_root, split='train', prefer_supported=False):
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        return None
    class_names = sorted(os.listdir(split_dir))
    if prefer_supported:
        supported = [name for name in class_names
                     if any(token in name.lower() for token in ('healthy', 'early_blight', 'late_blight'))]
        class_names = supported + [name for name in class_names if name not in supported]
    for class_name in class_names:
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(IMAGE_EXTS):
                return os.path.join(class_dir, name)
    return None


def main():
    parser = argparse.ArgumentParser(description='Check whether the project can run')
    parser.add_argument('--data', help='dataset root containing train/ and val/')
    parser.add_argument('--model', default=C.DISEASE_MODEL_PATH)
    parser.add_argument('--deep', action='store_true', help='run one real image through the pipeline')
    parser.add_argument('--classify', action='store_true', help='also test the disease model')
    args = parser.parse_args()

    print('Python: %s' % sys.version.replace('\n', ' '))
    missing = []
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            print('  OK %-12s %s' % (module_name, getattr(module, '__version__', '')))
        except Exception as exc:
            missing.append(module_name)
            print('  MISSING %-12s %s' % (module_name, exc))
    if missing:
        print('\nMissing modules: %s' % ', '.join(missing))
        print('Install with: python -m pip install -r requirements.txt')
        return 1

    data_root = os.path.abspath(os.path.expanduser(args.data)) if args.data else C.DATA_ROOT
    print('\nData root: %s' % data_root)
    dataset_ok = False
    for split in ('train', 'val'):
        split_dir = os.path.join(data_root, split)
        if not os.path.isdir(split_dir):
            print('  MISSING split: %s' % split_dir)
            continue
        classes = [name for name in os.listdir(split_dir)
                   if os.path.isdir(os.path.join(split_dir, name))]
        images = sum(count_images(os.path.join(split_dir, name)) for name in classes)
        print('  OK %-5s classes=%d images=%d' % (split, len(classes), images))
        if split == 'train' and classes and images:
            dataset_ok = True
    if not dataset_ok:
        print('\nDataset is not ready. Set DEFAULT_DATA_ROOT in config.py or pass --data.')
        return 2

    model_ready = os.path.isfile(args.model)
    print('\nDisease model: %s' % ('OK ' + args.model if model_ready else 'NOT TRAINED'))
    if model_ready:
        metadata_path = args.model + '.json'
        if os.path.isfile(metadata_path):
            with open(metadata_path, encoding='utf-8') as fp:
                metadata = json.load(fp)
            print('  Training samples: %s' % metadata.get('samples', 'unknown'))
            print('  Class counts: %s' % metadata.get('class_counts', {}))
        validation_path = args.model + '.validation.json'
        if os.path.isfile(validation_path):
            with open(validation_path, encoding='utf-8') as fp:
                validation = json.load(fp)
            print('  Validation accuracy: %.3f' % validation.get('accuracy', 0.0))
    if args.classify and not model_ready:
        print('Cannot test classification because the model does not exist.')
        return 3

    if args.deep:
        from main import run, print_result
        from disease import load_classifier
        image_path = first_image(data_root, prefer_supported=args.classify)
        if not image_path:
            print('No image found for the deep check.')
            return 4
        classifier = load_classifier(args.model) if args.classify else None
        print('\nRunning pipeline on: %s' % image_path)
        result = run(image_path, classifier=classifier)
        print_result(result)
        if not result['res']['valid']:
            print('Deep check failed: leaf segmentation did not produce a valid result.')
            return 5
        print('\nDEEP CHECK PASSED')
    else:
        print('\nENVIRONMENT CHECK PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
