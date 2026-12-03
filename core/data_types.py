# -*- coding: utf-8 -*-
"""§4.6 pipeline 输出结构：贯穿 GUI / eval / records 的统一数据类型。"""
from __future__ import annotations

import math

import cv2
import numpy as np
from dataclasses import dataclass, field


def box_to_quad(box: tuple) -> list:
    """(x, y, w, h) → [[x,y]×4] 左上起顺时针——全系统 quad 顶点序的唯一权威定义。

    §6.2 GT（CCPD 解析 / 自采标注）与 PlateResult.plate_quad 均按此序；
    eval/metrics 与 tools/ccpd_gt 从这里引用，不得各自另写一份。
    """
    x, y, w, h = box
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def quad_from_contour(cnt: np.ndarray) -> list:
    """轮廓的 minAreaRect 四角点，顺序化为"左上起顺时针"（屏幕坐标系）。

    顶点序与 box_to_quad 同规：先按相对中心极角排序（屏幕坐标 y 向下，
    极角升序即顺时针），起点取最上（并列取最左）的点。
    locator（候选旋转 quad）与 rectify（校正前四角点）共用，勿另写。
    """
    pts = [(float(x), float(y)) for x, y in cv2.boxPoints(cv2.minAreaRect(cnt))]
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    k = min(range(4), key=lambda i: (ordered[i][1], ordered[i][0]))
    return [[ordered[(k + i) % 4][0], ordered[(k + i) % 4][1]] for i in range(4)]


@dataclass
class CharPred:
    """单字符预测结果。"""
    image: object | None = None   # 归一化字符图（numpy 数组）
    cls_id: int = -1              # CLASSES 中的索引；-1 = 未识别
    confidence: float = 0.0
    seg_conf: float = 0.0         # 分割位置置信度（投影谷深度）

    @property
    def text(self) -> str:
        from config import CLASSES
        return CLASSES[self.cls_id] if 0 <= self.cls_id < len(CLASSES) else "?"


@dataclass
class PlateResult:
    """pipeline 全流程输出（GUI / eval / records 三处共用）。"""
    stage_thumbs: dict = field(default_factory=dict)  # 中间图：preprocess/gray/clahe/color_mask/edge_mask/candidates/plate
    candidates: list = field(default_factory=list)    # [(score, box(x,y,w,h)), ...] 排序后
    plate_box: tuple | None = None    # 最终定位框 (x, y, w, h)，轴对齐，原图坐标，None=未定位
    plate_quad: list | None = None    # 最终定位区域四角点 [[x,y]×4 左上起顺时针]，原图坐标
                                      # ——§6.1 多边形 IoU 的唯一评测数据源
    rect_angle: float | None = None   # 校正角度（GUI 中间展示量）
    chars: list = field(default_factory=list)  # list[CharPred]
    text: str | None = None           # 整牌字符串
    status: str = "empty_input"       # config.Status 8 值之一
    message: str = ""                 # 失败原因 / 异常消息（unknown_error 时必填）

    def to_display_text(self) -> str:
        return self.text if self.text else ""
