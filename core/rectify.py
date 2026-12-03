# -*- coding: utf-8 -*-
"""§4.3 校正：minAreaRect 粗校正 + 大倾角四角点透视校正。

成员 B 负责。输入：光照补偿彩色图 clahe 中候选框对应区域（§4.6 接线表）。

避坑（§9.1）：cv2.minAreaRect 角度 ∈ [-90, 0)，接近 ±45° 时宽高互换，
校正前必须按长边统一取向。
"""
from __future__ import annotations

import cv2
import numpy as np


def rectify(clahe: np.ndarray, box: tuple, cfg):
    """对候选做倾斜/透视校正。

    参数:
        clahe: 光照补偿彩色图（缩放图坐标）
        box:   候选框 (x, y, w, h)，缩放图坐标
        cfg:   PlateConfig

    返回:
        (plate_img, angle, quad):
        plate_img: 校正后车牌图，尺寸 (cfg.plate_h, cfg.plate_w)
        angle:     校正角度（float，GUI 中间展示量）
        quad:      校正前候选四角点 [[x,y]×4]（缩放图坐标，pipeline 换算回原图）
        失败时抛异常 → pipeline 映射为 rect_failed。
    """
    raise NotImplementedError("校正模块：成员 B 实现（core/rectify.py）")
