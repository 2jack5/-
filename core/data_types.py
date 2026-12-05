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

    先按 x 分左右两组，各组再按 y 分上下，固定输出 [TL, TR, BR, BL]，
    避免上仰车牌右上角 y 更小导致 min(y,x) 把右上误作起点而旋转 90°。
    """
    pts = [(float(x), float(y)) for x, y in cv2.boxPoints(cv2.minAreaRect(cnt))]
    by_x = sorted(pts, key=lambda p: p[0])
    left2 = sorted(by_x[:2], key=lambda p: p[1])
    right2 = sorted(by_x[2:], key=lambda p: p[1])
    return [[left2[0][0], left2[0][1]],
            [right2[0][0], right2[0][1]],
            [right2[1][0], right2[1][1]],
            [left2[1][0], left2[1][1]]]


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
