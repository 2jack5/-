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


def _canonical_quad(pts_like) -> np.ndarray:
    """任意四角点规范化为 [TL, TR, BR, BL] float32 数组。"""
    pts = np.array(pts_like, dtype=np.float32)
    by_x = pts[np.argsort(pts[:, 0])]
    l2 = by_x[:2][np.argsort(by_x[:2, 1])]
    r2 = by_x[2:][np.argsort(by_x[2:, 1])]
    return np.array([l2[0], r2[0], r2[1], l2[1]], dtype=np.float32)


def _trim_non_plate_margins(plate: np.ndarray, cfg) -> np.ndarray:
    """裁剪透视校正后残留在四周的非蓝底保险杠/边框留白，减少分割槽位偏移。"""
    hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
    bmask = cv2.inRange(hsv, (90, 45, 35), (135, 255, 255))
    xs = np.where((bmask > 0).mean(axis=0) > 0.18)[0]
    ys = np.where((bmask > 0).mean(axis=1) > 0.18)[0]
    if len(xs) > int(0.35 * cfg.plate_w) and len(ys) > int(0.30 * cfg.plate_h):
        x0, x1 = max(0, int(xs[0]) - 2), min(cfg.plate_w, int(xs[-1]) + 3)
        y0, y1 = max(0, int(ys[0]) - 2), min(cfg.plate_h, int(ys[-1]) + 3)
        if (x1 - x0) > 0.45 * cfg.plate_w and (y1 - y0) > 0.45 * cfg.plate_h:
            return cv2.resize(plate[y0:y1, x0:x1], (cfg.plate_w, cfg.plate_h),
                              interpolation=cv2.INTER_CUBIC)
    return plate


def rectify(clahe: np.ndarray, box: tuple, cfg, quad_hint: list | None = None):
    """对候选做倾斜/透视校正（新契约）。

    优先用 quad_hint 走四角点透视变换 + 蓝底外缘裁剪，规避纯仿射裁剪遗留的
    倾斜/边框偏移；无 quad_hint 时保留旧版 minAreaRect + 仿射扩画布路径。
    """
    if clahe is None or clahe.size == 0 or box is None:
        raise ValueError("校正输入为空")

    x, y, w, h = [int(v) for v in box]
    pad = 2
    ox, oy = max(0, x - pad), max(0, y - pad)
    crop = clahe[oy:y + h + pad, ox:x + w + pad]
    if crop.size == 0:
        raise ValueError(f"候选区域越界: box={box}")

    if quad_hint is not None and len(quad_hint) == 4:
        src = _canonical_quad(quad_hint)
        top_edge = src[1] - src[0]
        theta = float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))
        dst = np.array([[0, 0], [cfg.plate_w, 0],
                        [cfg.plate_w, cfg.plate_h], [0, cfg.plate_h]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        plate = cv2.warpPerspective(clahe, M, (cfg.plate_w, cfg.plate_h),
                                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        plate = _trim_non_plate_margins(plate, cfg)
        return plate, round(theta, 2), src.tolist()

    mask = _plate_mask(crop)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        plate = cv2.resize(crop, (cfg.plate_w, cfg.plate_h), interpolation=cv2.INTER_CUBIC)
        return plate, 0.0, [[ox, oy], [ox + w, oy], [ox + w, oy + h], [ox, oy + h]]

    cnt = max(cnts, key=cv2.contourArea)
    quad = quad_from_contour(cnt)
    quad = [[px + ox, py + oy] for px, py in quad]

    rect = cv2.minAreaRect(cnt)
    box_pts = cv2.boxPoints(rect)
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
    M[0, 2] += new_w / 2 - cx
    M[1, 2] += new_h / 2 - cy
    out = cv2.warpAffine(crop, M, (new_w, new_h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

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
    plate = _trim_non_plate_margins(plate, cfg)
    return plate, round(theta, 2), quad
