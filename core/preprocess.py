# -*- coding: utf-8 -*-
"""§4.1 预处理：读图缩放 / 去噪 / 光照补偿。

坐标红线（§4.6）：内部缩放到 max_side，返回 scale 供各模块把候选坐标
换算回原图坐标系。所有下游坐标一律原图坐标系。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessOut:
    color: np.ndarray      # 原尺寸彩色图（未缩放，坐标基准）
    gray: np.ndarray       # 去噪灰度图（缩放后尺寸，边缘通道输入）
    clahe: np.ndarray      # 光照补偿彩色图（缩放后尺寸，颜色通道/评分/校正输入）
    scale: float           # 缩放系数：原图坐标 = 缩放坐标 / scale


def load_image(path: str) -> np.ndarray:
    """读图；失败抛 ValueError → pipeline 映射为 invalid_file。"""
    data = np.fromfile(path, dtype=np.uint8)  # 兼容中文路径
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像文件: {path}")
    return img


def preprocess(img_bgr: np.ndarray, cfg) -> PreprocessOut:
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("输入图像为空")

    color = img_bgr.copy()

    # 1) 缩放到统一最大边长（保留坐标换算系数：原图坐标 = 缩放坐标 / scale）
    h, w = color.shape[:2]
    max_dim = max(h, w)
    if max_dim > cfg.max_side:
        scale = float(cfg.max_side) / max_dim
        small = cv2.resize(color, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = color

    # 2) 高斯去噪（灰度）
    k = cfg.gauss_ksize if cfg.gauss_ksize % 2 == 1 else cfg.gauss_ksize + 1
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (k, k), 0)

    # 3) 光照补偿：CLAHE 只作用于亮度通道（LAB 的 L）。
    #    严禁对 BGR 三通道各做一遍——H/S 被改变会使蓝色掩码与白色字符掩码失真（§4.1）。
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return PreprocessOut(color=color, gray=gray, clahe=enhanced, scale=scale)
