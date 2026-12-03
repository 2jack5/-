# -*- coding: utf-8 -*-
"""§4.2 定位：颜色 + 边缘双通道候选搜索 → 合并去重 → 评分器。

成员 A 负责。输入接线（§4.6）：
- 颜色通道：光照补偿彩色图 clahe（HSV）——暗光下原图 V 值偏低，原图做 HSV 会使蓝色掩码失效
- 边缘通道：去噪灰度图 gray（垂直 Sobel）
- 评分器：clahe（蓝色占比项）+ gray（Sobel 边缘密度项）

输出坐标：缩放图坐标系（pipeline 统一换算回原图）。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    box: tuple            # (x, y, w, h) 轴对齐外接框（缩放图坐标）
    score: float = 0.0    # 评分器总分
    channel: str = "?"    # "color" / "edge"
    parts: dict = None    # 各评分项明细（答辩讲解用）


def _color_channel(clahe: np.ndarray, cfg) -> list:
    """颜色通道：HSV 蓝底掩码 → 水平长核闭运算 → 轮廓候选。TODO 实现。"""
    # hsv = cv2.cvtColor(clahe, cv2.COLOR_BGR2HSV)
    # mask = cv2.inRange(hsv, (cfg.h_lo, cfg.s_lo, cfg.v_lo), (cfg.h_hi, 255, 255))
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.color_morph_ksize, 3))
    # mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # return [cv2.boundingRect(c) for c in contours if 过滤]
    raise NotImplementedError("颜色通道：成员 A 实现（core/locator.py）")


def _edge_channel(gray: np.ndarray, cfg) -> list:
    """边缘通道：垂直 Sobel → 二值化 → 水平膨胀 → 轮廓候选。TODO 实现。"""
    # sobel = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    # 二值化（cfg.edge_thresh==0 时 Otsu）→ 水平长核膨胀 → findContours
    raise NotImplementedError("边缘通道：成员 A 实现（core/locator.py）")


def score_candidates(cands: list, clahe: np.ndarray, gray: np.ndarray, cfg) -> list:
    """评分器（§4.2，不写死 3:1 的关键）：
    - 面积占比 ∈ [min_area_ratio, max_area_ratio]
    - 宽高比 ∈ [aspect_lo, aspect_hi]（远离 3.0 扣分，不一票否决）
    - 蓝色像素占比 / Sobel 边缘密度
    加权总分排序。TODO 实现。
    """
    raise NotImplementedError("候选评分器：成员 A 实现（core/locator.py）")


def locate(clahe: np.ndarray, gray: np.ndarray, cfg) -> list:
    """双通道融合入口。返回按分数降序的 Candidate 列表（可为空 = no_candidate）。"""
    cands: list = []
    try:
        for b in _color_channel(clahe, cfg):
            cands.append(Candidate(box=b, channel="color"))
    except NotImplementedError:
        pass  # 骨架期：通道未实现则跳过，pipeline 据此报 no_candidate
    try:
        for b in _edge_channel(gray, cfg):
            cands.append(Candidate(box=b, channel="edge"))
    except NotImplementedError:
        pass
    if not cands:
        return []
    return score_candidates(cands, clahe, gray, cfg)
