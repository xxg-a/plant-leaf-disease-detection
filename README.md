# 基于颜色与形态学分析的植物叶片病害检测系统

传统图像处理方法实现，不使用深度学习。数据集为 PlantVillage（`PlantVillage/train`、`PlantVillage/val`）。

## 环境

Python 3.8 或更高版本，依赖见 `requirements.txt`。首次使用先安装依赖：

```bash
python -m pip install -r requirements.txt
```

Windows 可双击 `check_env.bat` 检查环境，双击 `start_gui.bat` 启动图形界面。

## 运行

```bash
python main.py --image 图片路径           # 单图检测，打印结果
python main.py --image 图片路径 --method hsv   # 指定分割方法 hsv|lab|rgb|kmeans
python main.py --demo                     # 生成 results/figures/demo.png
python main.py --batch 10                 # 批量处理，导出 results/batch_results.csv
python src/gui_app.py                     # 启动图形界面
python calibrate.py --per 80              # 参数网格标定（train 集）
python experiments.py --full --split val  # val 集全量评测
python experiments.py --full --split all --all-classes   # 全 38 类 54,305 张评测
python report_figures.py                  # 生成报告图表
```

## 模块划分

| 模块 | 文件 | 职责 |
|---|---|---|
| M1 图像获取与规范化 | `src/preprocess.py` | 读取、白平衡、高斯/中值去噪、HSV/Lab 变换、超绿指数、Otsu |
| M2 叶片分割与几何测量 | `src/seg_leaf.py` | 超绿指数分割叶片、实心度判据的凸包修复、轮廓几何量 |
| M3 病斑检测与特征提取 | `src/seg_lesion.py` | HSV/Lab/RGB 阈值、K-means 聚类、形态学、形状特征筛选 |
| M4 严重度评估 | `src/severity.py` | 感染率计算与等级判定 |
| M5 人机交互与可视化 | `src/gui_app.py` | 双栏对比、参数滑条、实时结果面板 |
| M6 性能评测与对比分析 | `experiments.py`、`calibrate.py`、`src/evaluate.py` | 颜色空间对比、参数标定、指标计算 |
| 公共 | `src/morphology.py`、`src/features.py` | 形态学操作、轮廓与形状特征（圆形度等） |

全部算法参数集中在 `config.py`；标定得到的最优参数存于 `results/best_params.json`。

## 输出

- `results/figures/` 结果图
- `results/batch_results.csv` 批量处理指标表
