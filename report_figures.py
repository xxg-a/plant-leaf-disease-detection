import os
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, 'results', 'figures')
BROWN = ('blight', 'Blight', 'spot', 'Spot', 'rust', 'Rust', 'scorch', 'Scorch', 'Measles', 'rot')


def load(name):
    p = os.path.join(ROOT, 'results', name)
    if not os.path.exists(p):
        return []
    return list(csv.DictReader(open(p, encoding='utf-8-sig')))


def scope_plot():
    rows = [r for r in load('metrics_by_class_all38.csv') if r['method'] == 'hsv']
    if not rows:
        return
    rows.sort(key=lambda r: float(r['mean_ratio']))
    names = [r['cls'].replace('___', ' / ').replace('_', ' ') for r in rows]
    vals = [float(r['mean_ratio']) for r in rows]
    cols = ['#C44E52' if any(k in r['cls'] for k in BROWN) else '#8C8C8C' for r in rows]
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(10, 12))
    b = ax.barh(range(len(rows)), vals, color=cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel('平均病斑面积占比 %')
    ax.set_title('38 类全部病害的感染率分布（红色=褐变型坏死斑）', fontsize=12)
    for i, (bar, v) in enumerate(zip(b, vals)):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2, '%.1f' % v, va='center', fontsize=6.5)
    ax.axvline(5, color='#4C72B0', ls='--', lw=1)
    ax.text(5.2, 1, '判定阈值', color='#4C72B0', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'scope_38classes.png'), dpi=120)
    plt.close()
    print('saved scope_38classes.png')


def hist_plot():
    rows = [r for r in load('metrics_by_class_main.csv') if r['method'] == 'hsv']
    if not rows:
        return
    cls = [r['cls'] for r in rows]
    mean = [float(r['mean_ratio']) for r in rows]
    std = [float(r['std_ratio']) for r in rows]
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b = ax.bar(range(len(cls)), mean, yerr=std, capsize=5,
               color=['#55A868' if 'healthy' in c else '#C44E52' for c in cls])
    ax.set_xticks(range(len(cls)))
    ax.set_xticklabels([c.replace('___', '\n').replace('_', ' ') for c in cls], fontsize=8)
    ax.set_ylabel('感染率 %')
    ax.set_title('各类别感染率均值与标准差（hsv，全量 train+val）')
    for bar, v in zip(b, mean):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, '%.1f' % v, ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'ratio_by_class.png'), dpi=120)
    plt.close()
    print('saved ratio_by_class.png')


if __name__ == '__main__':
    scope_plot()
    hist_plot()
