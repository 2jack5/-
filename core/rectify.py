# -*- coding: utf-8 -*-
"""§4.3 校正：minAreaRect 粗校正 + 大倾角四角点透视校正。

成员 B 负责。输入：光照补偿彩色图 clahe 中候选框对应区域（§4.6 接线表）。

移植说明（2026-12-03，源自旧项目 src/rectify.py，"已修 3 bug"版完整保留）：
旧版相对指南原代码修了三个 bug，本移植全部继承：
  1) 灰度图直接 findContours 会抓整图边界 → 先做颜色掩膜/边缘二值化；
  2) 旋转中心写 (w/2,h/2) 而非 rect 真实中心 → 车牌平移出画面 → 用 rect[0]；
  3) warpAffine 输出仍用原 (w,h) → 切掉边角字符 → 按旋转后包围盒扩画布。
与旧版差异（新契约 §4.3）：
  - 输出 plate_img 固定 (cfg.plate_h=140, cfg.plate_w=440)——旧版返回任意
    尺寸 crop，新分割契约依赖固定投影区间；
  - 返回 quad（校正前候选的 minAreaRect 四角点，缩放图坐标，pipeline 换算
    回原图）——旧版无此输出，评测 quad 的数据源；
  - 角度取向沿用旧版"最长边方向角"方案（规避 minAreaRect angle ∈[-90,0)
    接近 ±45° 宽高互换的歧义，§9.1 避坑）。

成员 B 导学（对照旧代码逐行读，答辩要能讲）：
  - theta 为什么用最长边而不是 minAreaRect 的 angle 字段；
  - 扩画布的 cos/sin 组合公式为什么长这样（旋转后包围盒）；
  - BGR→HSV 掩膜失败时为什么退回 Canny（纯色/低对比车牌）。
"""
from __future__ import annotations

import cv2
import numpy as np

from core.data_types import quad_from_contour


def _plate_mask(crop: np.ndarray) -> np.ndarray:
    """蓝/黄底牌掩膜；占比过低（纯色/低对比）退回 Canny 边缘（旧版逻辑保留）。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (90, 50, 30), (140, 255, 255))
    yellow = cv2.inRange(hsv, (15, 80, 80), (40, 255, 255))
    mask = cv2.bitwise_or(blue, yellow)
    if cv2.countNonZero(mask) < 0.05 * mask.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mask = cv2.Canny(gray, 50, 150)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))


def rectify(clahe: np.ndarray, box: tuple, cfg, quad_hint: list | None = None):
    """对候选做倾斜/透视校正（新契约）。

    参数:
        clahe: 光照补偿彩色图（缩放图坐标）
        box:   候选框 (x, y, w, h)，缩放图坐标
        cfg:   PlateConfig
        quad_hint: locator 给出的候选旋转四角点（缩放图坐标）——"校正前四角点"
              的权威来源。不传则用本模块蓝掩码轮廓现算（掩码偏饱和蓝区、
              易丢白边，val 实测会使评测 IoU 掉 ~4pp，2026-12-03）

    返回:
        (plate_img, angle, quad):
        plate_img: 校正后车牌图，固定 (cfg.plate_h, cfg.plate_w) = (140, 440)
        angle:     校正角度 float（GUI 中间展示量）
        quad:      校正前候选四角点 [[x,y]×4]（缩放图坐标，pipeline 换算回原图）
        失败: 抛异常 → pipeline 映射 rect_failed
    """
    if clahe is None or clahe.size == 0 or box is None:
        raise ValueError("校正输入为空")

    x, y, w, h = [int(v) for v in box]
    pad = 2
    # 裁候选区域（含 pad，越界裁剪）；记录 pad 后相对整图的偏移，用于 quad 换算
    ox, oy = max(0, x - pad), max(0, y - pad)
    crop = clahe[oy:y + h + pad, ox:x + w + pad]
    if crop.size == 0:
        raise ValueError(f"候选区域越界: box={box}")

    mask = _plate_mask(crop)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        # 掩膜整片失败：退回无校正的整框拉伸（仍可分割，角度 0，quad=AABB）
        plate = cv2.resize(crop, (cfg.plate_w, cfg.plate_h),
                           interpolation=cv2.INTER_CUBIC)
        return plate, 0.0, [[ox, oy], [ox + w, oy], [ox + w, oy + h], [ox, oy + h]]

    cnt = max(cnts, key=cv2.contourArea)
    if quad_hint is not None:
        quad = [[float(px), float(py)] for px, py in quad_hint]   # locator 候选四角（权威）
    else:
        quad = quad_from_contour(cnt)                   # crop 局部坐标
        quad = [[px + ox, py + oy] for px, py in quad]  # → 缩放图全局坐标

    rect = cv2.minAreaRect(cnt)
    box_pts = cv2.boxPoints(rect)
    # 用最长边的方向角求倾斜量，规避 angle 字段的符号/0-90 歧义（旧版方案）
    edges = [box_pts[(i + 1) % 4] - box_pts[i] for i in range(4)]
    longest = max(edges, key=lambda e: float(np.linalg.norm(e)))
    theta = float(np.degrees(np.arctan2(longest[1], longest[0])))
    if theta >= 90:
        theta -= 180
    if theta < -90:
        theta += 180

    cx, cy = rect[0]
    ch, cw = crop.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(np.ceil(cw * cos_a + ch * sin_a))
    new_h = int(np.ceil(cw * sin_a + ch * cos_a))
    M[0, 2] += new_w / 2 - cx                           # 旋转后车牌中心移到画布中心
    M[1, 2] += new_h / 2 - cy
    out = cv2.warpAffine(crop, M, (new_w, new_h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

    # 从旋转后画布中心截车牌矩形，归一到标准尺寸（新契约：固定 140×440）
    rw, rh = rect[1]
    long_side, short_side = max(rw, rh), min(rw, rh)
    ccx, ccy = new_w / 2, new_h / 2
    x1 = int(max(0, ccx - long_side / 2))
    y1 = int(max(0, ccy - short_side / 2))
    x2 = int(min(new_w, ccx + long_side / 2))
    y2 = int(min(new_h, ccy + short_side / 2))
    plate = out[y1:y2, x1:x2]
    if plate.size == 0 or plate.shape[0] < 5 or plate.shape[1] < 5:
        raise ValueError(f"校正后车牌区域过小: {plate.shape}")
    plate = cv2.resize(plate, (cfg.plate_w, cfg.plate_h), interpolation=cv2.INTER_CUBIC)
    return plate, round(theta, 2), quad
