# -*- coding: utf-8 -*-
"""§4.5 字符特征：训练与推理共用的唯一特征实现（自实现 HOG）。

红线 1：tools/train_classifier.py 与 core/recognizer.py 必须用同一个函数
提特征——两边各写一份参数迟早不一致，训练/推理分布悄悄漂移，这类 bug
表现为"训练准确率很高、推理莫名拉胯"且极难排查。

红线 2：HOG 为 numpy 自实现（OpenCV 5.x 已移除 HOGDescriptor，不再依赖）。
实现 = Dalal-Triggs 经典配置：灰度 → 8×8 cell 内 9 bin 方向投票（无符号
0–180°）→ 16×16 block、步长 8、L2 归一化 → 展平。维度：48×48 → 900，
64×64 → 1764（_feature_dim 同式自检）。
"""
from __future__ import annotations

import cv2
import numpy as np

_CELL = 8          # cell 边长
_BIN = 9           # 方向 bin 数（无符号 0–180°）
_BLOCK = 2         # block = 2×2 cells（16×16），步长 1 cell（8px）


def _hog_gray(gray: np.ndarray) -> np.ndarray:
    """单通道图 → HOG 特征向量（float32）。"""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ori = np.rad2deg(np.arctan2(gy, gx)) % 180.0          # 无符号方向 0–180

    H, W = g.shape
    ncy, ncx = H // _CELL, W // _CELL
    bins = np.zeros((ncy, ncx, _BIN), np.float32)
    for cy in range(ncy):
        for cx in range(ncx):
            m = mag[cy*_CELL:(cy+1)*_CELL, cx*_CELL:(cx+1)*_CELL]
            o = ori[cy*_CELL:(cy+1)*_CELL, cx*_CELL:(cx+1)*_CELL]
            # 线性插值到相邻 bin（Dalal 论文的三线性简化为双线性）
            b0 = o / (180.0 / _BIN)
            lo = np.floor(b0).astype(int) % _BIN
            w1 = b0 - np.floor(b0)
            w1 = np.where((o <= 0) | (o >= 180), 0.0, w1)  # 边界处不插值
            bins[cy, cx] += np.bincount((lo).ravel(), weights=(m * (1 - w1)).ravel(), minlength=_BIN) \
                + np.bincount(((lo + 1) % _BIN).ravel(), weights=(m * w1).ravel(), minlength=_BIN)

    # 16×16 block、步长 8，L2 归一化
    feats = []
    for by in range(ncy - _BLOCK + 1):
        for bx in range(ncx - _BLOCK + 1):
            v = bins[by:by+_BLOCK, bx:bx+_BLOCK].ravel()
            n = np.linalg.norm(v) + 1e-6
            feats.append(v / n)
    return np.concatenate(feats).astype(np.float32)


def char_feature(img: np.ndarray, size: int) -> np.ndarray:
    """字符图（BGR 或灰度，任意尺寸）→ 定长 HOG 特征向量。

    步骤：灰度 → CLAHE（抗光照）→ resize 到 size×size → 自实现 HOG。
    与 segmenter 的等比缩放无关——分类器输入统一由本函数定尺。
    """
    if img is None or img.size == 0:
        return np.zeros(_feature_dim(size), dtype=np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return _hog_gray(gray)


def _feature_dim(size: int) -> int:
    nc = size // _CELL
    return (nc - _BLOCK + 1) ** 2 * _BLOCK * _BLOCK * _BIN


def feature_dim(cfg) -> tuple:
    """(省份特征维度, 字母数字特征维度)——训练脚本自检用。"""
    return _feature_dim(cfg.province_size), _feature_dim(cfg.alnum_size)
