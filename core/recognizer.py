# -*- coding: utf-8 -*-
"""§4.5 字符识别：双分支分类器（自主实现）+ HyperLPR3 基线接口。

成员 C 负责。输入：分割输出的归一化字符图（§4.6 接线表）。

主路线（双分支）：
- 第 1 位省份汉字（31 类）：小型 CNN（PyTorch 2~3 层卷积，输入 64×64）
  ——汉字是全流程最大失分点，结构相近汉字在 32×32 HOG 上区分度不足
- 第 2~7 位字母数字（34 类）：HOG + 线性 SVM（scikit-learn，输入 48×48）
- 消融保留（优先级低，时间允许再做）：65 类单分支
- Plan B（验收环境兜底，§4.5）：验收机装不了 PyTorch 时，省份位降级为
  "字体合成模板 + 归一化互相关模板匹配"（纯 OpenCV，仍属自主实现）

类别 id 统一用 config.CLASSES 索引（65 类清单唯一来源）。
模型文件放 cfg.model_dir（默认 models/，提交时进 05_模型与来源说明）。
"""
from __future__ import annotations

import os

from core.data_types import CharPred


class Recognizer:
    """双分支分类器骨架。模型未训练时 recognize() 返回占位结果（GUI 可跑通流程）。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_dir = cfg.model_dir
        # TODO 成员 C：加载 models/province_cnn.pt 与 models/alnum_svm.joblib
        self.province_model = None
        self.alnum_model = None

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
        """省份 CNN 推理（Plan B：模板匹配互相关）。TODO 成员 C 实现。"""
        return -1, 0.0  # 骨架期占位：未识别

    def _predict_alnum(self, img) -> tuple:
        """HOG+SVM 推理。TODO 成员 C 实现。"""
        return -1, 0.0  # 骨架期占位：未识别
