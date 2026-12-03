# -*- coding: utf-8 -*-
"""§4.6 pipeline：串全流程——输入 (图像, Config) → PlateResult。

架构红线（§3）：
- 本模块只接收 (图像, Config)，不含任何 GUI 代码；
- GUI 只改 Config 并展示每步输出；eval/ 用同一 pipeline 无界面批量跑；
- 每个阶段 try/except，任何失败返回带 status 原因的结构化结果，绝不抛异常崩 GUI；
- 非预期异常落 Status.UNKNOWN_ERROR 并附异常消息；
- 所有输出坐标一律原图坐标系（预处理内部缩放后换算回去）。

单步执行：stage ∈ {"full", "locate", "rectify", "segment", "recognize"}，
GUI 单步按钮复用本函数（§5.4）。
"""
from __future__ import annotations

import logging

import numpy as np

from config import Status
from core.data_types import PlateResult, box_to_quad
from core.preprocess import preprocess, load_image
from core import locator, rectify, segmenter
from core.recognizer import Recognizer


def run_pipeline(img_bgr: np.ndarray | None, cfg, stage: str = "full",
                 recognizer: Recognizer | None = None) -> PlateResult:
    result = PlateResult()
    try:
        # ---- 输入校验 ----
        if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
            result.status, result.message = Status.EMPTY_INPUT, "输入图像为空"
            return result

        # ---- 预处理（已实现）----
        pp = preprocess(img_bgr, cfg)
        result.stage_thumbs.update({"color": pp.color, "gray": pp.gray, "clahe": pp.clahe})

        # ---- 定位 ----
        masks: dict = {}
        try:
            cands = locator.locate(pp.clahe, pp.gray, cfg, masks_out=masks)
            result.stage_thumbs.update(masks)  # 颜色/边缘掩码中间图（§5.2 数据展示）
        except Exception as e:  # 定位阶段整体失败
            logging.getLogger(__name__).debug("阶段异常", exc_info=True)
            result.status, result.message = Status.UNKNOWN_ERROR, f"定位阶段异常: {e}"
            return result
        if not cands:
            result.status, result.message = Status.NO_CANDIDATE, "未检测到候选区域"
            return result
        # 坐标红线（§4.6）：候选框与 plate_box/plate_quad 一致，换算回原图坐标系
        result.candidates = [
            (c.score, tuple(int(v / pp.scale) for v in c.box)) for c in cands
        ]
        best = cands[0]
        # 坐标换算回原图（缩放图坐标 / scale）——定位成功即赋值 box 与 quad 兜底，
        # stage="locate" 时也能直接评测定位率（不依赖后续校正）；
        # 校正成功后 plate_quad 覆盖为透视四角（更贴合倾斜车牌）
        result.plate_box = tuple(int(v / pp.scale) for v in best.box)
        # 评测 quad：优先用检测轮廓的旋转四角点（倾斜车牌的 AABB IoU 有物理上限），
        # 无轮廓信息时回退 box_to_quad；校正成功后再覆盖为透视四角
        if best.quad:
            result.plate_quad = [[int(x / pp.scale), int(y / pp.scale)]
                                 for x, y in best.quad]
        else:
            result.plate_quad = box_to_quad(result.plate_box)
        if stage == "locate":
            result.status = Status.OK
            return result

        # ---- 校正 ----
        try:
            plate_img, angle, quad = rectify.rectify(pp.clahe, best.box, cfg,
                                                     quad_hint=best.quad)
        except Exception as e:
            logging.getLogger(__name__).debug("阶段异常", exc_info=True)
            result.status, result.message = Status.RECT_FAILED, f"校正失败: {e}"
            return result
        if quad is not None:
            result.plate_quad = [[int(x / pp.scale), int(y / pp.scale)] for x, y in quad]
        result.rect_angle = angle
        result.stage_thumbs["plate"] = plate_img
        if stage == "rectify":
            result.status = Status.OK
            return result

        # ---- 字符分割 ----
        try:
            char_imgs = segmenter.segment(plate_img)
        except segmenter.SegCountAbnormal as e:
            result.status, result.message = Status.SEG_COUNT_ABNORMAL, f"分割异常，请人工核对: {e}"
            return result
        except Exception as e:
            logging.getLogger(__name__).debug("阶段异常", exc_info=True)
            result.status, result.message = Status.SEG_FAILED, f"字符分割失败: {e}"
            return result
        if stage == "segment":
            result.status = Status.OK
            return result

        # ---- 字符识别 ----
        if recognizer is None:
            recognizer = Recognizer(cfg)
        try:
            result.chars = recognizer.recognize(char_imgs)
        except Exception as e:
            logging.getLogger(__name__).debug("阶段异常", exc_info=True)
            result.status, result.message = Status.UNKNOWN_ERROR, f"识别阶段异常: {e}"
            return result
        result.text = "".join(c.text for c in result.chars) if result.chars else None
        result.status = Status.OK
        return result

    except Exception as e:  # 兜底：非预期异常
        logging.getLogger(__name__).debug("阶段异常", exc_info=True)
        result.status, result.message = Status.UNKNOWN_ERROR, f"非预期异常: {e}"
        return result


def run_image(path: str, cfg, stage: str = "full") -> PlateResult:
    """从文件跑全流程（eval/ 与 smoke_test 共用入口）。"""
    try:
        img = load_image(path)
    except Exception as e:
        r = PlateResult()
        r.status, r.message = Status.INVALID_FILE, f"非法文件: {e}"
        return r
    return run_pipeline(img, cfg, stage=stage)
