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

from core.data_types import quad_from_contour as _quad_from_contour  # 单一来源（data_types）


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
    """颜色通道：HSV 蓝底掩码 → 水平长核闭运算（+开运算断车身粘连）→ 轮廓候选（缩放图坐标）。

    返回 (boxes, raw_blue_mask, contours)，boxes[i] 与 contours[i] 一一对应。
    """
    hsv = cv2.cvtColor(clahe, cv2.COLOR_BGR2HSV)
    raw_mask = cv2.inRange(hsv, (cfg.h_lo, cfg.s_lo, cfg.v_lo), (cfg.h_hi, 255, 255))
    k_close = max(3, int(cfg.color_morph_ksize))
    # 1) 直接闭运算保留小/薄车牌轮廓；2) 先开运算断掉与蓝车身的细桥再宽闭运算跨越"·"间隙
    mask_direct = cv2.morphologyEx(
        raw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, 3))
    )
    mask_open = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask_clean = cv2.morphologyEx(
        mask_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close + 4, 3))
    )
    boxes: list = []
    all_cnts: list = []
    src = [mask_direct, mask_clean]
    if getattr(cfg, "morph_union_vertical", False):
        vkernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, k_close))
        src.append(cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, vkernel))
    for m in src:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > 60:
                boxes.append(cv2.boundingRect(c))
                all_cnts.append(c)
    return boxes, raw_mask, all_cnts


def _edge_channel(gray: np.ndarray, cfg) -> tuple[list, np.ndarray, list]:
    """边缘通道：垂直 Sobel → 二值化 → 闭运算连接字符 + 竖向开运算抹除格栅横线 → 轮廓候选。"""
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    mag = cv2.convertScaleAbs(sobel_x)        # 字符竖条纹梯度，避免格栅水平线粘连整车
    if cfg.edge_thresh == 0:                  # 0 = 自动 Otsu
        _, mask = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(mag, cfg.edge_thresh, 255, cv2.THRESH_BINARY)
    k_close = max(3, int(cfg.edge_morph_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, k_close - 4), 3)))
    boxes: list = []
    all_cnts: list = []
    src = [mask]
    if getattr(cfg, "morph_union_vertical", False):
        vkernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, k_close))
        src.append(cv2.dilate(mask, vkernel))
    for m in src:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > 80:
                boxes.append(cv2.boundingRect(c))
                all_cnts.append(c)
    return boxes, mask, all_cnts


def _suppress_duplicates(scored: list, iou_dedup: float = 0.55) -> list:
    """按评分降序去重，并抑制被完整车牌包含的半块残片（如缺失省份位的 5 字符子框）。"""
    kept: list = []
    for c in scored:
        cx1, cy1, cw, ch = c.box
        c_area = max(cw * ch, 1)
        suppress = False
        for k in kept:
            if _rect_iou(c.box, k.box) >= iou_dedup:
                suppress = True
                break
            kx1, ky1, kw, kh = k.box
            ix = max(0, min(cx1 + cw, kx1 + kw) - max(cx1, kx1))
            iy = max(0, min(cy1 + ch, ky1 + kh) - max(cy1, ky1))
            if (ix * iy) / c_area > 0.70 and (kw * kh) > c_area * 1.25:
                suppress = True
                break
        if not suppress:
            kept.append(c)
    return kept


def score_candidates(cands: list, clahe: np.ndarray, gray: np.ndarray,
                     cfg, color_mask: np.ndarray, sobel_mag: np.ndarray) -> list:
    """评分器（§4.2，不写死 3:1 的关键）：旋转四角内计算蓝色/白字/边缘/比例/面积得分。"""
    img_area = float(clahe.shape[0] * clahe.shape[1])
    hsv = cv2.cvtColor(clahe, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 110), (180, 120, 255))
    w_char = getattr(cfg, "w_char", 0.10)
    scored: list = []
    for c in cands:
        x, y, w, h = c.box
        if w <= 0 or h <= 0:
            continue
        if c.contour is not None:
            rect = cv2.minAreaRect(c.contour)
            (_, _), (rw, rh), _ = rect
            if min(rw, rh) <= 3:
                continue
            pts = cv2.boxPoints(rect)
            edges = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
            longest = max(edges, key=lambda e: float(np.linalg.norm(e)))
            ang = abs(float(np.degrees(np.arctan2(longest[1], longest[0]))))
            if ang > 90:
                ang = 180 - ang
            if ang > 50:                         # 排除近竖直立柱/边框误检
                continue
            aspect_true = max(rw, rh) / min(rw, rh)
            ar_rot = (rw * rh) / img_area
        else:
            aspect_true = w / float(h)
            ar_rot = (w * h) / img_area

        if ar_rot < cfg.min_area_ratio or ar_rot > cfg.max_area_ratio:
            continue                             # 面积硬门槛（§4.2 区间）
        if aspect_true < 1.6 or aspect_true > 6.0:
            continue

        if cfg.aspect_lo <= aspect_true <= cfg.aspect_hi:
            s_aspect = 1.0 - 0.20 * abs(aspect_true - 3.14) / 1.5
        else:
            dist = min(abs(aspect_true - cfg.aspect_lo), abs(aspect_true - cfg.aspect_hi))
            s_aspect = max(0.0, 0.80 - dist / 1.5)  # 出界渐降，不一票否决

        if 0.004 <= ar_rot <= 0.06:
            s_area = 1.0
        elif 0.002 <= ar_rot < 0.004:
            s_area = 0.7
        elif ar_rot < 0.002:
            s_area = 0.4
        else:
            s_area = 0.5

        x1, y1, x2, y2 = (max(0, x), max(0, y),
                          min(clahe.shape[1], x + w), min(clahe.shape[0], y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        if c.quad:
            q_pts = np.array(c.quad, dtype=np.int32)
            qmask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.fillPoly(qmask, [q_pts - np.array([x1, y1])], 255)
        else:
            qmask = np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)
        qarea = max(float(np.count_nonzero(qmask)), 1.0)
        blue_ratio = float(np.count_nonzero(color_mask[y1:y2, x1:x2] & qmask)) / qarea
        white_ratio = float(np.count_nonzero(white_mask[y1:y2, x1:x2] & qmask)) / qarea
        roi_mag = sobel_mag[y1:y2, x1:x2]
        edge_density = min(1.0, float(roi_mag[qmask > 0].mean()) / 120.0) if np.any(qmask > 0) else 0.0
        s_char = min(1.0, white_ratio / 0.12) * 0.5 + 0.5 * min(1.0, edge_density / 0.4)

        total = (cfg.w_color * blue_ratio + cfg.w_edge * edge_density
                 + cfg.w_aspect * s_aspect + cfg.w_area * s_area + w_char * s_char)
        c.score = round(total, 4)
        c.parts = {
            "area_ratio": round(ar_rot, 5), "aspect_aabb": round(w / float(h), 2),
            "aspect_true": round(aspect_true, 2),
            "s_aspect": round(s_aspect, 3), "s_area": round(s_area, 3),
            "blue_ratio": round(blue_ratio, 3), "white_ratio": round(white_ratio, 3),
            "edge_density": round(edge_density, 3), "s_char": round(s_char, 3),
            "weights": {"color": cfg.w_color, "edge": cfg.w_edge,
                        "aspect": cfg.w_aspect, "area": cfg.w_area, "char": w_char},
        }
        scored.append(c)

    scored.sort(key=lambda c: c.score, reverse=True)
    return _suppress_duplicates(scored)


def locate(clahe: np.ndarray, gray: np.ndarray, cfg,
           masks_out: dict | None = None) -> list:
    """双通道融合入口。返回按分数降序的 Candidate 列表（可为空 = no_candidate）。

    masks_out 传入 dict 时回填 {"color_mask", "edge_mask"} 供 GUI 展示中间图。
    """
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_mag = cv2.convertScaleAbs(sobel_x)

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

    return score_candidates(cands, clahe, gray, cfg, color_mask, sobel_mag)
