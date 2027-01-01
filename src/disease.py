"""Classical-feature disease classifier for healthy / early blight / late blight."""

import os
import json
import warnings

import cv2
import numpy as np

from config import DATA_ROOT, DISEASE_MODEL_PATH
from src.preprocess import imread, normalize
from src.seg_leaf import leaf_mask
from src.seg_lesion import lesion_mask, filter_spots
from src.severity import assess
from src.features import leaf_measure

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
LABELS = ('healthy', 'early_blight', 'late_blight')
DISPLAY_NAMES = {
    'healthy': '健康',
    'early_blight': '早疫病',
    'late_blight': '晚疫病',
    'unknown': '未知',
}


def canonical_label(class_name):
    name = str(class_name).lower()
    if 'healthy' in name:
        return 'healthy'
    if 'early_blight' in name or 'early blight' in name:
        return 'early_blight'
    if 'late_blight' in name or 'late blight' in name:
        return 'late_blight'
    return None


def _hist(values, bins, limits):
    hist, _ = np.histogram(values, bins=bins, range=limits)
    total = float(hist.sum())
    return (hist / total).astype(np.float32) if total else hist.astype(np.float32)


def extract_features(bgr, leaf, lesion, severity):
    """Return a fixed-length numeric feature vector from one segmented image."""
    leaf_pixels = bgr[leaf > 0]
    if len(leaf_pixels) == 0:
        return np.zeros(47, dtype=np.float32)
    hsv_leaf = cv2.cvtColor(leaf_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab_leaf = cv2.cvtColor(leaf_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    h_hist = _hist(hsv_leaf[:, 0], 12, (0, 180))
    s_hist = _hist(hsv_leaf[:, 1], 8, (0, 256))
    v_hist = _hist(hsv_leaf[:, 2], 8, (0, 256))
    lab_stats = np.array([
        lab_leaf[:, 0].mean(), lab_leaf[:, 0].std(),
        lab_leaf[:, 1].mean(), lab_leaf[:, 1].std(),
        lab_leaf[:, 2].mean(), lab_leaf[:, 2].std(),
    ], dtype=np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    texture = np.array([
        float(gray[leaf > 0].std()),
        float(cv2.Laplacian(gray, cv2.CV_64F)[leaf > 0].var()),
        float(severity.get('ratio', 0.0)),
        float(severity.get('count', 0)),
        float(severity.get('mean_circ', 0.0)),
        float(severity.get('mean_area', 0.0)),
    ], dtype=np.float32)
    lesion_pixels = bgr[lesion > 0]
    if len(lesion_pixels):
        hsv_lesion = cv2.cvtColor(lesion_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lesion_stats = np.array([
            hsv_lesion[:, 0].mean(), hsv_lesion[:, 0].std(),
            hsv_lesion[:, 1].mean(), hsv_lesion[:, 1].std(),
            hsv_lesion[:, 2].mean(), hsv_lesion[:, 2].std(),
            len(lesion_pixels) / float(len(leaf_pixels)),
        ], dtype=np.float32)
    else:
        lesion_stats = np.zeros(7, dtype=np.float32)
    features = np.concatenate([h_hist, s_hist, v_hist, lab_stats, texture, lesion_stats])
    if features.size != 47:
        raise ValueError('unexpected feature length: %d' % features.size)
    return features.astype(np.float32)


def _iter_training_images(data_root, split, per_class):
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        raise ValueError('dataset split not found: %s' % split_dir)
    items = []
    for class_name in sorted(os.listdir(split_dir)):
        label = canonical_label(class_name)
        class_dir = os.path.join(split_dir, class_name)
        if label is None or not os.path.isdir(class_dir):
            continue
        files = sorted(os.path.join(class_dir, name) for name in os.listdir(class_dir)
                       if name.lower().endswith(IMAGE_EXTS))
        if per_class and len(files) > per_class:
            indexes = np.linspace(0, len(files) - 1, per_class, dtype=int)
            files = [files[i] for i in indexes]
        items.extend((label, path) for path in files)
    if not items:
        raise ValueError('no supported class folders found; need healthy, early_blight or late_blight')
    return items


def _analyze_for_training(path):
    bgr = imread(path)
    if bgr is None or bgr.size == 0:
        raise ValueError('cannot read image')
    normalized = normalize(bgr)
    leaf = leaf_mask(normalized)
    leaf_info = leaf_measure(leaf)[0]
    leaf_area = leaf_info['area'] if leaf_info else 0.0
    lesion, _ = filter_spots(lesion_mask(normalized, leaf, 'hsv'))
    severity = assess(leaf_area, int((lesion > 0).sum()), [],
                      image_area=bgr.shape[0] * bgr.shape[1])
    if not severity['valid']:
        raise ValueError(severity['warning'])
    return extract_features(bgr, leaf, lesion, severity)


def normalize_data_root(path, split='train'):
    """Accept the dataset root, a split folder, or a folder containing PlantVillage."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isdir(os.path.join(path, split)):
        return path
    name = os.path.basename(path).lower()
    parent = os.path.dirname(path)
    if name in ('train', 'val') and os.path.isdir(os.path.join(parent, 'train')):
        return parent
    nested = os.path.join(path, 'PlantVillage')
    if os.path.isdir(os.path.join(nested, split)):
        return nested
    raise FileNotFoundError('dataset split not found: %s\nSelected folder: %s'
                            % (os.path.join(path, split), path))


def train_classifier(data_root=None, split='train', per_class=300, model_path=None):
    data_root = normalize_data_root(data_root or DATA_ROOT, split)
    model_path = model_path or DISEASE_MODEL_PATH
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError('scikit-learn is required; run pip install scikit-learn') from exc

    selected = _iter_training_images(data_root, split, per_class)
    features, labels, skipped = [], [], 0
    for index, (label, path) in enumerate(selected, 1):
        try:
            features.append(_analyze_for_training(path))
            labels.append(label)
        except Exception as exc:
            skipped += 1
            warnings.warn('skip %s: %s' % (path, exc))
        if index % 100 == 0 or index == len(selected):
            print('Feature extraction: %d/%d' % (index, len(selected)), flush=True)
    if len(features) < 6 or len(set(labels)) < 2:
        raise ValueError('not enough valid training images; need at least 2 disease classes')
    X = np.vstack(features)
    y = np.asarray(labels)
    model = Pipeline([
        ('scale', StandardScaler()),
        ('forest', RandomForestClassifier(
            n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1)),
    ])
    report_text = ''
    counts = {label: int((y == label).sum()) for label in sorted(set(y))}
    can_validate = len(y) >= 15 and min(counts.values()) >= 3
    if can_validate:
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        model.fit(X_train, y_train)
        prediction = model.predict(X_valid)
        report_text = classification_report(y_valid, prediction, digits=3, zero_division=0)
        print('Validation accuracy: %.3f' % accuracy_score(y_valid, prediction))
        print(report_text)
    model.fit(X, y)
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump(model, model_path)
    metadata = {
        'model_path': os.path.abspath(model_path),
        'data_root': os.path.abspath(data_root),
        'split': split,
        'samples': int(len(y)),
        'skipped': int(skipped),
        'class_counts': counts,
        'validation_report': report_text,
        'features': 'leaf HSV histograms + Lab statistics + texture + lesion shape/color',
    }
    with open(model_path + '.json', 'w', encoding='utf-8') as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)
    return metadata


def evaluate_classifier(data_root=None, split='val', per_class=100, model_path=None):
    data_root = normalize_data_root(data_root or DATA_ROOT, split)
    model_path = model_path or DISEASE_MODEL_PATH
    classifier = load_classifier(model_path)
    if classifier is None:
        raise FileNotFoundError('disease model not found: %s' % model_path)
    selected = _iter_training_images(data_root, split, per_class)
    features, labels, skipped = [], [], 0
    for index, (label, path) in enumerate(selected, 1):
        try:
            features.append(_analyze_for_training(path))
            labels.append(label)
        except Exception as exc:
            skipped += 1
            warnings.warn('skip %s: %s' % (path, exc))
        if index % 100 == 0 or index == len(selected):
            print('Validation features: %d/%d' % (index, len(selected)), flush=True)
    if not features:
        raise ValueError('no valid validation images found')

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    X = np.vstack(features)
    y = np.asarray(labels)
    prediction = classifier.model.predict(X)
    names = sorted(set(y))
    report_text = classification_report(y, prediction, labels=names, digits=3, zero_division=0)
    matrix = confusion_matrix(y, prediction, labels=names)
    result = {
        'model_path': os.path.abspath(model_path),
        'data_root': os.path.abspath(data_root),
        'split': split,
        'samples': int(len(y)),
        'skipped': int(skipped),
        'accuracy': float(accuracy_score(y, prediction)),
        'labels': names,
        'confusion_matrix': matrix.tolist(),
        'classification_report': report_text,
    }
    print('Independent validation accuracy: %.3f' % result['accuracy'])
    print(report_text)
    print('Confusion matrix labels:', names)
    print(matrix)
    output_path = model_path + '.validation.json'
    with open(output_path, 'w', encoding='utf-8') as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    print('Validation report -> %s' % output_path)
    return result


class DiseaseClassifier:
    def __init__(self, model_path=None):
        self.model_path = model_path or DISEASE_MODEL_PATH
        self.model = None
        self.metadata = {}

    def load(self):
        import joblib
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(self.model_path)
        self.model = joblib.load(self.model_path)
        metadata_path = self.model_path + '.json'
        if os.path.isfile(metadata_path):
            with open(metadata_path, encoding='utf-8') as fp:
                self.metadata = json.load(fp)
        return self

    def predict(self, result):
        severity = result['res']
        if not severity.get('valid', False):
            return {'label': 'unknown', 'confidence': 0.0,
                    'probabilities': {}, 'warning': severity.get('warning', 'segmentation failed')}
        vector = extract_features(result['img'], result['leaf'], result['mask'], severity)
        probabilities = self.model.predict_proba(vector.reshape(1, -1))[0]
        labels = list(self.model.classes_)
        index = int(np.argmax(probabilities))
        return {
            'label': str(labels[index]),
            'confidence': float(probabilities[index]),
            'probabilities': {str(label): float(value)
                              for label, value in zip(labels, probabilities)},
            'warning': '',
        }


def load_classifier(model_path=None, warn=True):
    classifier = DiseaseClassifier(model_path)
    try:
        return classifier.load()
    except FileNotFoundError:
        if warn:
            print('Disease model not found: %s. Train it with --train-classifier first.'
                  % classifier.model_path)
        return None
