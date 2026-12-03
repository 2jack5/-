# -*- coding: utf-8 -*-
"""§4.5 字符识别：双分支分类器（自主实现）+ HyperLPR3 基线接口。

成员 C 负责。输入：分割输出的归一化字符图（§4.6 接线表）。

v1（2026-12-03，已接入）：双分支 HOG-SVM
- 省份汉字（31 类，64×64）：自实现 HOG（core/features）+ LinearSVC
  ——设计文档主路线是省份位小 CNN，CNN 作为升级项；本 HOG-SVM 同时是
  CNN 的消融基线（§4.5 消融保留条款）
- 字母数字（34 类，48×48）：同上
- 特征由 core/features.char_feature 统一提供（训练/推理同函数，防漂移）
- 模型未加载/文件缺失时返回 (-1, 0.0)，pipeline 照常出 '?'

类别 id 统一用 config.CLASSES 索引（65 类清单唯一来源）。
模型文件 models/{province,alnum}_svm.joblib（tools/train_classifier.py 产出，
meta.json 记录特征口径与训练指标，提交进 05_模型与来源说明）。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from config import CLASSES
from core.data_types import CharPred
from core.features import char_feature

_PROV_OFFSET = len(CLASSES) - 34  # CLASSES = 省份(31) + 字母数字(34)，省份在 0..30


class Recognizer:
    """双分支 HOG-SVM。模型缺失时降级为未识别（GUI 可跑通流程）。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_dir = Path(cfg.model_dir)
        self.province_model = None
        self.alnum_model = None
        try:
            self._load_models()
        except Exception as e:
            print(f"[recognizer] 模型加载失败，识别降级为未识别: {e}")

    def _load_models(self):
        import joblib
        p = self.model_dir / "province_svm.joblib"
        a = self.model_dir / "alnum_svm.joblib"
        if p.exists():
            self.province_model = joblib.load(p)   # {"pipeline": clf, "classes": [...]}
        if a.exists():
            self.alnum_model = joblib.load(a)

    def recognize(self, char_imgs: list) -> list:
        """输入 segment() 输出的字符图列表，返回 list[CharPred]（长度与输入一致）。

        第 1 位走省份分支，2~7 位走字母数字分支。
        """
        preds = []
        for i, (img, seg_conf) in enumerate(char_imgs):
            if img is None:
                preds.append(CharPred(seg_conf=seg_conf))
                continue
            if i == 0:
                cls_id, conf = self._predict_province(img)
            else:
                cls_id, conf = self._predict_alnum(img)
            preds.append(CharPred(image=img, cls_id=cls_id, confidence=conf, seg_conf=seg_conf))
        return preds

    def _predict_province(self, img) -> tuple:
        """省份分支：HOG 特征 → LinearSVC；decision_function softmax 作置信度。"""
        if self.province_model is None:
            return -1, 0.0
        return self._predict(self.province_model, img, self.cfg.province_size,
                             offset=0, classes=self.province_model.get("classes"))

    def _predict_alnum(self, img) -> tuple:
        """字母数字分支：同上，类别映射到 CLASSES 的偏移段。"""
        if self.alnum_model is None:
            return -1, 0.0
        return self._predict(self.alnum_model, img, self.cfg.alnum_size,
                             offset=_PROV_OFFSET, classes=self.alnum_model.get("classes"))

    @staticmethod
    def _predict(model: dict, img, size: int, offset: int, classes) -> tuple:
        try:
            clf = model["pipeline"]
            x = char_feature(img, size).reshape(1, -1)
            idx = int(clf.predict(x)[0])
            if 0 <= idx < len(classes) or True:
                conf = 0.0
                if hasattr(clf, "decision_function"):
                    d = clf.decision_function(x)[0]
                    if d.ndim == 0:
                        conf = 0.5  # 二分类情形（理论不出现在 31/34 类）
                    else:
                        e = np.exp(d - d.max())
                        conf = float(e[idx] / e.sum())
                return idx + offset, round(conf, 3)
        except Exception:
            return -1, 0.0
        return -1, 0.0
