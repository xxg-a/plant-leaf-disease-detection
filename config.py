GAUSS_KSIZE = 5
GAUSS_SIGMA = 1.2
MEDIAN_KSIZE = 5
USE_WB = True

LEAF_S_MIN = 25
LEAF_EXG_OFF = 10
LEAF_CLOSE = 11
LEAF_SOLIDITY = 0.85
LEAF_HULL_ITER = 12

LESION_H_MAX = 30
LESION_S_MIN = 40
LESION_V_MIN = 25
LESION_V_MAX = 200
LESION_DARK_V = 80
LESION_LAB_A = 138
LESION_RGB_D = 10
KMEANS_K = 3
KMEANS_A_MIN = 130

GRID = {
    'hsv': dict(h_max=[20, 25, 30, 35], s_min=[30, 40, 50], dark_v=[60, 70, 80, 90]),
    'lab': dict(a_min=[126, 130, 134, 138, 142]),
    'rgb': dict(rgb_d=[0, 5, 10, 15, 20]),
    'kmeans': dict(k=[2, 3, 4], km_a=[128, 132, 136, 140]),
}

OPEN_K = 3
CLOSE_K = 5
LESION_EDGE = 2
MIN_AREA = 15
BIG_AREA = 300
MIN_CIRC = 0.12
MAX_ASPECT = 6.0

GRADE = ((0.05, '健康'), (0.20, '轻度'), (0.50, '中度'), (1.01, '重度'))

CLASSES = (
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___healthy',
    'Potato___Early_blight', 'Potato___Late_blight',
)
# ==================== 数据路径配置（在这里修改） ====================
# 数据集根目录下应包含 train/ 和 val/，每个类别一个子文件夹。
# 设置优先级：环境变量 PLANTVILLAGE_ROOT > data_root.txt > DEFAULT_DATA_ROOT。
# 方法一：直接把下面的路径改成数据集所在目录。
# 方法二：在本文件同目录的 data_root.txt 中写入一行数据根目录。
# 方法三：运行时加 --data 参数，或在命令行设置 PLANTVILLAGE_ROOT。
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
DEFAULT_DATA_ROOT = _os.path.join(_HERE, 'PlantVillage')


def _resolve_data_root():
    env_path = _os.environ.get('PLANTVILLAGE_ROOT')
    if env_path:
        return _os.path.abspath(_os.path.expanduser(env_path))
    config_file = _os.path.join(_HERE, 'data_root.txt')
    if _os.path.isfile(config_file):
        with open(config_file, 'r', encoding='utf-8-sig') as fp:
            saved_path = fp.readline().strip()
        if saved_path:
            return _os.path.abspath(_os.path.expanduser(saved_path))
    return _os.path.abspath(_os.path.expanduser(DEFAULT_DATA_ROOT))


DATA_ROOT = _resolve_data_root()
MIN_LEAF_COVERAGE = 0.01
DISEASE_MODEL_PATH = _os.path.join(_HERE, 'results', 'disease_model.joblib')
# =====================================================================
