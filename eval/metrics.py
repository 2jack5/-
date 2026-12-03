# -*- coding: utf-8 -*-
"""§6.1 评测指标实现。

定位率：倾斜/透视条件下一律用四点多边形 IoU（§9.9）——自实现
Shoelace 面积 + 凸多边形裁剪，与 GT/plate_quad 同一原图坐标系直接比对。
"""
from __future__ import annotations


def _area(poly) -> float:
    """Shoelace 公式面积（取绝对值）。"""
    n = len(poly)
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _clip(subject: list, clipper: list) -> list:
    """Sutherland–Hodgman 多边形裁剪（clipper 须为凸多边形）。

    顶点序约定：box_to_quad / §6.2 GT 均为 shoelace 正面积序（屏幕坐标下
    左上→右上→右下→左上），此时 inside = 点在有向边 a→b 左侧（叉积 ≥ 0）。
    交点用标准参数化求交：仅当 p_in ≠ q_in 时调用，d1−d2 必不为 0。
    """
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p, q, a, b):
        d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        d2 = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        t = d1 / (d1 - d2)
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

    output = list(subject)
    n = len(clipper)
    for i in range(n):
        a, b = clipper[i], clipper[(i + 1) % n]
        input_pts = output
        output = []
        if not input_pts:
            break
        for j in range(len(input_pts)):
            p, q = input_pts[j], input_pts[(j + 1) % len(input_pts)]
            p_in, q_in = inside(p, a, b), inside(q, a, b)
            if p_in:
                output.append(p)
                if not q_in:
                    output.append(intersect(p, q, a, b))
            elif q_in:
                output.append(intersect(p, q, a, b))
    return output


def polygon_iou(quad_a: list, quad_b: list) -> float:
    """两个四角点列表 [[x,y]×4] 的多边形 IoU，∈[0,1]。

    退化（任一多边形面积≈0）时返回 0。
    """
    a = [(float(x), float(y)) for x, y in quad_a]
    b = [(float(x), float(y)) for x, y in quad_b]
    area_a, area_b = _area(a), _area(b)
    if area_a <= 1e-6 or area_b <= 1e-6:
        return 0.0
    inter_pts = _clip(a, b)
    if len(inter_pts) < 3:
        return 0.0
    inter = _area(inter_pts)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_to_quad(box: tuple) -> list:
    """(x, y, w, h) → [[x,y]×4] 左上起顺时针（与 §6.2 GT 格式一致）。"""
    x, y, w, h = box
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
