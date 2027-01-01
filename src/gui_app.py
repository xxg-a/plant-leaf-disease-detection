import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

import config as C
from src.preprocess import imread, normalize
from src.seg_leaf import leaf_mask
from src.seg_lesion import lesion_mask, filter_spots
from src.severity import assess
from src.features import leaf_measure, contours_of
from src.disease import DISPLAY_NAMES, load_classifier, train_classifier

VIEW = 420


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('叶片病害检测系统')
        self.geometry('1120x800')
        self.n = None
        self.raw = None
        self.classifier = load_classifier(C.DISEASE_MODEL_PATH, warn=False)
        self._ui()

    def _ui(self):
        top = tk.Frame(self)
        top.pack(fill='x', padx=10, pady=8)
        tk.Button(top, text='打开图片', command=self.open_img).pack(side='left')
        tk.Label(top, text='  方法').pack(side='left')
        self.method = ttk.Combobox(top, values=['hsv', 'lab', 'rgb', 'kmeans'], width=8)
        self.method.set('hsv')
        self.method.pack(side='left')
        self.method.bind('<<ComboboxSelected>>', self.refresh)
        self.load_button = tk.Button(top, text='加载病害模型', command=self.load_model)
        self.load_button.pack(side='left', padx=8)
        self.train_button = tk.Button(top, text='训练病害模型', command=self.train_model)
        self.train_button.pack(side='left')
        self.model_status = tk.Label(top, text='')
        self.model_status.pack(side='left', padx=8)
        self._update_model_status()

        mid = tk.Frame(self)
        mid.pack(fill='both', expand=True, padx=10)
        self.left = tk.Label(mid)
        self.left.pack(side='left', padx=6)
        self.right = tk.Label(mid)
        self.right.pack(side='left', padx=6)

        box = tk.LabelFrame(self, text='参数')
        box.pack(fill='x', padx=10, pady=6)
        self.vars = {}
        for key, label, lo, hi, val in (
            ('h_max', 'H 上限', 0, 60, C.LESION_H_MAX),
            ('s_min', 'S 下限', 0, 150, C.LESION_S_MIN),
            ('v_max', 'V 上限', 60, 255, C.LESION_V_MAX),
            ('dark_v', '坏死 V', 20, 150, C.LESION_DARK_V),
            ('ok', '开运算核', 0, 9, C.OPEN_K),
            ('ck', '闭运算核', 0, 15, C.CLOSE_K),
            ('min_area', '最小面积', 0, 200, C.MIN_AREA),
        ):
            v = tk.IntVar(value=val)
            self.vars[key] = v
            ttk.Scale(box, from_=lo, to=hi, variable=v, orient='horizontal',
                      length=150, command=self.refresh).pack(side='left', padx=8)
            tk.Label(box, text=label).pack(side='left')

        self.info = tk.Label(self, text='请选择一张叶片图片', justify='left',
                             font=('Consolas', 12))
        self.info.pack(pady=8)

    def _update_model_status(self):
        if self.classifier is None:
            self.model_status.config(text='病害模型: 未加载', fg='#B00020')
        else:
            self.model_status.config(text='病害模型: 已加载', fg='#18794E')

    def load_model(self):
        self.classifier = load_classifier(C.DISEASE_MODEL_PATH)
        self._update_model_status()
        if self.classifier is not None:
            messagebox.showinfo('模型加载', '病害分类模型加载成功。')
        self.refresh()

    def train_model(self):
        data_root = filedialog.askdirectory(initialdir=C.DATA_ROOT,
                                            title='选择数据集文件夹（根目录、train 或 val 均可）')
        if not data_root:
            return
        self.train_button.config(state='disabled')
        self.load_button.config(state='disabled')
        self.model_status.config(text='病害模型: 训练中...', fg='#1565C0')
        self.config(cursor='watch')

        def worker():
            try:
                metadata = train_classifier(data_root=data_root, split='train',
                                            per_class=300, model_path=C.DISEASE_MODEL_PATH)
            except Exception as exc:
                self.after(0, lambda message=str(exc): self._training_failed(message))
            else:
                self.after(0, lambda value=metadata: self._training_finished(value))

        threading.Thread(target=worker, daemon=True).start()

    def _training_finished(self, metadata):
        self.classifier = load_classifier(C.DISEASE_MODEL_PATH, warn=False)
        self._update_model_status()
        self.train_button.config(state='normal')
        self.load_button.config(state='normal')
        self.config(cursor='')
        messagebox.showinfo('训练完成', '病害模型训练完成。\n样本数: %d\n保存位置: %s'
                            % (metadata['samples'], metadata['model_path']))
        self.refresh()

    def _training_failed(self, message):
        self._update_model_status()
        self.train_button.config(state='normal')
        self.load_button.config(state='normal')
        self.config(cursor='')
        messagebox.showerror('训练失败', message)

    def _odd(self, k):
        k = int(k)
        return 0 if k == 0 else (k | 1)

    def open_img(self):
        p = filedialog.askopenfilename(
            initialdir=C.DATA_ROOT,
            filetypes=[('image', '*.jpg *.JPG *.png *.jpeg')])
        if not p:
            return
        self.raw = imread(p)
        if self.raw is None:
            messagebox.showerror('读取失败', '无法读取这张图片。')
            return
        self.n = normalize(self.raw, wb=C.USE_WB)
        self.refresh()

    def refresh(self, *_):
        if self.n is None:
            return
        t0 = time.time()
        v = {k: x.get() for k, x in self.vars.items()}
        leaf = leaf_mask(self.n)
        lm = leaf_measure(leaf)[0]
        leaf_area = lm['area'] if lm else 0.0
        m = lesion_mask(self.n, leaf, self.method.get(),
                        ok=self._odd(v['ok']), ck=self._odd(v['ck']),
                        h_max=v['h_max'], s_min=v['s_min'],
                        v_min=C.LESION_V_MIN, v_max=v['v_max'], dark_v=v['dark_v'])
        m2, feats = filter_spots(m, min_area=v['min_area'])
        r = assess(leaf_area, int((m2 > 0).sum()), feats,
                   image_area=self.raw.shape[0] * self.raw.shape[1])
        disease_text = '病害类型: 未加载模型'
        if self.classifier is not None and r['valid']:
            result = dict(img=self.raw, leaf=leaf, mask=m2, res=r)
            disease = self.classifier.predict(result)
            disease_text = '病害类型: %s (%.1f%%)' % (
                DISPLAY_NAMES.get(disease['label'], disease['label']),
                disease['confidence'] * 100)
        warning_text = ('\n警告: %s' % r['warning']) if r['warning'] else ''
        ms = (time.time() - t0) * 1000

        ov = self.raw.copy()
        for c in contours_of(leaf):
            cv2.drawContours(ov, [c], -1, (0, 200, 0), 2)
        for c in contours_of(m2):
            cv2.drawContours(ov, [c], -1, (0, 0, 255), 2)
        self._show(self.left, ov)
        self._show(self.right, m2)

        self.info.config(text=(
            '叶片面积 %8.0f px    病斑面积 %8.0f px\n'
            '病斑占比 %8.2f %%    等级: %s\n'
            '病斑个数 %8d       平均圆形度 %.3f   平均面积 %.1f px\n'
            '%s\n'
            '耗时 %.0f ms%s'
            % (r['leaf_area'], r['lesion_area'], r['ratio'] * 100, r['level'],
               r['count'], r['mean_circ'], r['mean_area'], disease_text, ms,
               warning_text)), fg='#B00020' if not r['valid'] else '#202020')

    def _show(self, lab, img):
        h, w = img.shape[:2]
        s = VIEW / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = ImageTk.PhotoImage(Image.fromarray(img))
        lab.imgtk = im
        lab.config(image=im)


if __name__ == '__main__':
    App().mainloop()
