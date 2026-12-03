# -*- coding: utf-8 -*-
"""§4.2 定位：颜色 + 边缘双通道候选搜索 → 合并去重 → 评分器。

成员 A 负责。输入接线（§4.6）：
- 颜色通道：光照补偿彩色图 clahe（HSV）——暗光下原图 V 值偏低，原图做 HSV 会使蓝色掩码失效
- 边缘通道：去噪灰度图 gray（垂直 Sobel）
- 评分器：clahe（蓝色占比项）+ gray（Sobel 边缘密度项）

输出坐标：缩放图坐标系（pipeline 统一换算回原图）。

移植说明（2026-12-03，源自旧项目 src/locator.py 单 HSV 分支）：
- 旧版参数（H100–130 / S≥60 / 水平闭核）保留为起点，新版颜色核宽、S/V
  下限、比例区间均由 PlateConfig 管理（GUI 可调）；
- 旧版 ratio 2.2–4.0 硬门槛 → 新版按 §4.2 改为软评分（远离 3.0 扣分，
  不一票否决——验收教师拿倾斜图测试时靠边缘通道兜底）；
- 新增：边缘通道（旧版 locate_sobel 当时是第 5 周 TODO，从未实现）、
  候选合并去重、四项加权评分器（旧版只取最大面积）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Candidate:
    box: tuple            # (x, y, w, h) 轴对齐外接框（缩放图坐标）
    score: float = 0.0    # 评分器总分
    channel: str = "?"    # "color" / "edge"
    parts: dict = field(default_factory=dict)  # 各评分项明细（答辩讲解用）
    quad: list | None = None   # minAreaRect 旋转四角点（缩放图坐标，左上起顺时针）——
                               # 倾斜车牌的 AABB IoU 有物理上限（20° 时 ~0.48），
                               # 评测必须用旋转 quad（检测信息，非校正）
    contour: object = None     # 原始轮廓（评分器取真实宽高比用）


import math


def _quad_from_contour(cnt: np.ndarray) -> list:
    """轮廓的 minAreaRect 四角点，顺序化为"左上起顺时针"（屏幕坐标系）。

    顶点序与 core/data_types.box_to_quad 同规：先按相对中心极角排序
    （屏幕坐标 y 向下，极角升序即顺时针），起点取最上（并列取最左）的点。
    """
    pts = [(float(x), float(y)) for x, y in cv2.boxPoints(cv2.minAreaRect(cnt))]
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    k = min(range(4), key=lambda i: (ordered[i][1], ordered[i][0]))
    return [[ordered[(k + i) % 4][0], ordered[(k + i) % 4][1]] for i in range(4)]


def _rect_iou(a: tuple, b: tuple) -> float:
    """两个 (x,y,w,h) 的轴对齐 IoU（仅用于候选去重，评测 IoU 在 eval/metrics）。"""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _color_channel(clahe: np.ndarray, cfg) -> tuple[list, np.ndarray, list]:
    """颜色通道：HSV 蓝底掩码 → 水平长核闭运算 → 轮廓候选（缩放图坐标）。

    cfg.morph_union_vertical=True 时补一轮垂直核（3×ksize）取并集——
    中低角度倾斜车牌的水平连接失败兜底（val 失败分析驱动的增强，2026-12-03）。
    返回 (boxes, mask, contours)，boxes[i] 与 contours[i] 一一对应。
    """
    hsv = cv2.cvtColor(clahe, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (cfg.h_lo, cfg.s_lo, cfg.v_lo), (cfg.h_hi, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.color_morph_ksize, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    boxes: list = []
    all_cnts: list = []
    src = [mask]
    if getattr(cfg, "morph_union_vertical", False):
        vkernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, cfg.color_morph_ksize))
        src.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vkernel))
    for m in src:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > 0:
                boxes.append(cv2.boundingRect(c))
                all_cnts.append(c)
    return boxes, mask, all_cnts


def _edge_channel(gray: np.ndarray, cfg) -> tuple[list, np.ndarray, list]:
    """边缘通道：垂直 Sobel → 二值化 → 水平膨胀 → 轮廓候选（低光照兜底主力）。

    cfg.edge_grad_xy=True 时梯度取 |Sx| 与 |Sy| 较大者——倾斜车牌的字符
    竖条纹会变斜，纯 Sx 会漏（val 失败分析驱动的增强）。
    """
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    if getattr(cfg, "edge_grad_xy", False):
        sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        sobel = np.maximum(sobel_x, sobel_y)
    else:
        sobel = sobel_x
    mag = cv2.convertScaleAbs(sobel)          # 车牌字符竖条纹密集 → 垂直梯度能量高
    if cfg.edge_thresh == 0:                  # 0 = 自动 Otsu
        thresh, mask = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(mag, cfg.edge_thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.edge_morph_ksize, 3))
    mask = cv2.dilate(mask, kernel)
    boxes: list = []
    all_cnts: list = []
    src = [mask]
    if getattr(cfg, "morph_union_vertical", False):
        vkernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, cfg.edge_morph_ksize))
        src.append(cv2.dilate(mask, vkernel))
    for m in src:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > 0:
                boxes.append(cv2.boundingRect(c))
                all_cnts.append(c)
    return boxes, mask, all_cnts


def _merge(cands: list, iou_dedup: float = 0.5, prefer_color: bool = False) -> list:
    """两通道候选求并集，IoU 去重。

    默认保留面积较大者；cfg.dedup_prefer_color=True 时颜色通道候选优先——
    val 实验发现边缘通道的大噪声框在去重中挤掉颜色框会拉低 Top-1（2026-12-03）。
    """
    if prefer_color:
        cands = sorted(cands, key=lambda c: (c.channel != "color",
                                             c.box[2] * c.box[3]), reverse=True)
    else:
        cands = sorted(cands, key=lambda c: c.box[2] * c.box[3], reverse=True)
    kept: list = []
    for c in cands:
        if all(_rect_iou(c.box, k.box) < iou_dedup for k in kept):
            kept.append(c)
    return kept


def score_candidates(cands: list, clahe: np.ndarray, gray: np.ndarray,
                     cfg, color_mask: np.ndarray, sobel_mag: np.ndarray) -> list:
    """评分器（§4.2，不写死 3:1 的关键）。

    - 面积占比 ∈ [min_area_ratio, max_area_ratio]：硬门槛（极端过小/过大必非车牌）
    - 宽高比 ∈ [aspect_lo, aspect_hi]：软评分，出界按距离扣分、不一票否决
    - 蓝色像素占比 / Sobel 边缘密度：加权项（边缘通道候选靠蓝色占比复活，
      颜色通道候选靠边缘密度佐证）
    加权总分降序。每候选 parts 留各评分项明细，供 GUI 与答辩讲解。
    """
    img_area = float(clahe.shape[0] * clahe.shape[1])
    hsv = cv2.cvtColor(clahe, cv2.COLOR_BGR2HSV)
    scored: list = []
    for c in cands:
        x, y, w, h = c.box
        if w <= 0 or h <= 0:
            continue
        ar = w * h / img_area
        if ar < cfg.min_area_ratio or ar > cfg.max_area_ratio:
            continue                                  # 面积硬门槛（§4.2 区间）

        aspect = w / float(h)          # AABB 宽高比（倾斜时被压扁，仅留作明细）
        # 真实宽高比：取轮廓 minAreaRect 的长/短边——倾斜车牌的 AABB 比例
        # 会系统性缩小（20° 时 3.14→1.64），按它评分会冤枉倾斜车牌
        if c.contour is not None:
            (_, _), (rw, rh), _ = cv2.minAreaRect(c.contour)
            aspect_true = max(rw, rh) / max(min(rw, rh), 1e-6)
        else:
            aspect_true = aspect
        if cfg.aspect_lo <= aspect_true <= cfg.aspect_hi:
            s_aspect = 1.0
        else:
            dist = min(abs(aspect_true - cfg.aspect_lo), abs(aspect_true - cfg.aspect_hi))
            s_aspect = max(0.0, 1.0 - dist / 1.5)     # 出界渐降，不一票否决

        s_area = (1.0 if 0.002 <= ar <= 0.05
                  else 0.5 if ar <= 0.10 else 0.3)

        x1, y1, x2, y2 = (max(0, x), max(0, y),
                          min(clahe.shape[1], x + w), min(clahe.shape[0], y + h))
        roi_mask = color_mask[y1:y2, x1:x2]
        blue_ratio = (float(np.count_nonzero(roi_mask)) / (w * h)) if roi_mask.size else 0.0
        roi_mag = sobel_mag[y1:y2, x1:x2]
        edge_density = float(roi_mag.mean()) / 255.0 if roi_mag.size else 0.0

        total = (cfg.w_color * blue_ratio + cfg.w_edge * edge_density
                 + cfg.w_aspect * s_aspect + cfg.w_area * s_area)
        c.score = round(total, 4)
        c.parts = {
            "area_ratio": round(ar, 5), "aspect_aabb": round(aspect, 2),
            "aspect_true": round(aspect_true, 2),
            "s_aspect": round(s_aspect, 3), "s_area": round(s_area, 3),
            "blue_ratio": round(blue_ratio, 3), "edge_density": round(edge_density, 3),
            "weights": {"color": cfg.w_color, "edge": cfg.w_edge,
                        "aspect": cfg.w_aspect, "area": cfg.w_area},
        }
        scored.append(c)

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored


def locate(clahe: np.ndarray, gray: np.ndarray, cfg,
           masks_out: dict | None = None) -> list:
    """双通道融合入口。返回按分数降序的 Candidate 列表（可为空 = no_candidate）。

    masks_out 传入 dict 时回填 {"color_mask", "edge_mask"} 供 GUI 展示中间图。
    """
    # 边缘通道预计算 Sobel 幅值图（评分器与通道共用，避免重复算）
    sobel_mag = cv2.convertScaleAbs(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))

    cands: list = []
    color_boxes, color_mask, color_cnts = _color_channel(clahe, cfg)
    if getattr(cfg, "enable_edge_channel", True):
        edge_boxes, edge_mask, edge_cnts = _edge_channel(gray, cfg)
    else:
        edge_boxes, edge_mask, edge_cnts = [], np.zeros_like(clahe[:, :, 0]), []
    if masks_out is not None:
        masks_out["color_mask"] = color_mask
        masks_out["edge_mask"] = edge_mask

    for b, cnt in zip(color_boxes, color_cnts):
        cands.append(Candidate(box=b, channel="color",
                               quad=_quad_from_contour(cnt), contour=cnt))
    for b, cnt in zip(edge_boxes, edge_cnts):
        cands.append(Candidate(box=b, channel="edge",
                               quad=_quad_from_contour(cnt), contour=cnt))
    if not cands:
        return []

    cands = _merge(cands, prefer_color=getattr(cfg, "dedup_prefer_color", False))
    return score_candidates(cands, clahe, gray, cfg, color_mask, sobel_mag)
