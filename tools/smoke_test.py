# -*- coding: utf-8 -*-
"""§9.2 异常输入自测（四类）：纯色图 / 无车图 / 极糊图 / 非法文件。

目标：pipeline 对四类输入绝不抛异常崩 GUI，均返回结构化 status。
用法: python tools/smoke_test.py   （全过输出 PASS，退出码 0）
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PlateConfig
from core.pipeline import run_pipeline, run_image


def make_cases(tmp_dir: str):
    os.makedirs(tmp_dir, exist_ok=True)
    cases = []
    # ① 纯色图（蓝底，无车）
    pure = np.full((300, 400, 3), (200, 100, 0), dtype=np.uint8)
    cases.append(("纯色图", pure))
    # ② 无车图（黑色）
    cases.append(("无车图", np.zeros((300, 400, 3), dtype=np.uint8)))
    # ③ 极糊图（强高斯模糊的合成纹理）
    img = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    cases.append(("极糊图", cv2.GaussianBlur(img, (41, 41), 20)))
    # ④ 非法文件（写入非图像字节）
    bad = os.path.join(tmp_dir, "invalid.bin")
    with open(bad, "wb") as f:
        f.write(b"not an image")
    return cases, bad


def check(name, cond):
    global _failed
    print(("PASS" if cond else "FAIL"), name)
    if not cond:
        _failed = True


_failed = False


def test_polygon_iou():
    """多边形 IoU 单元测试（§6.1 定位率唯一数据源，此函数出错会静默污染全部实验数字）。"""
    from eval.metrics import polygon_iou, box_to_quad

    unit = box_to_quad((0, 0, 100, 100))
    # 全等 → 1
    check("IoU-全等=1", abs(polygon_iou(unit, unit) - 1.0) < 1e-9)
    # 横向平移半格：交 50×100=5000，并 10000+10000-5000=15000 → IoU=1/3
    shifted = box_to_quad((50, 0, 100, 100))
    iou = polygon_iou(unit, shifted)
    check("IoU-平移半格=1/3", abs(iou - 1 / 3) < 1e-6)
    # 不相交 → 0
    far = box_to_quad((200, 200, 100, 100))
    check("IoU-不相交=0", polygon_iou(unit, far) == 0.0)
    # 同中心旋转 45°（菱形，中心与 unit 一致）：交≈10000-4×(29.29²/2)=8284，IoU≈0.707
    rotated = [[50, 50 - 70.71], [50 + 70.71, 50], [50, 50 + 70.71], [50 - 70.71, 50]]
    iou_rot = polygon_iou(unit, rotated)
    check("IoU-同中心旋转45°≈0.707", 0.65 < iou_rot < 0.77)
    # 退化（面积≈0）→ 0
    degenerate = [[0, 0]] * 4
    check("IoU-退化=0", polygon_iou(degenerate, unit) == 0.0)
    # 对称性：IoU(a,b)==IoU(b,a)
    check("IoU-对称性", abs(polygon_iou(unit, shifted) - polygon_iou(shifted, unit)) < 1e-9)


def main():
    cfg = PlateConfig()
    tmp = os.path.join(os.path.dirname(__file__), "_smoke_tmp")
    cases, bad_path = make_cases(tmp)
    ok = True
    for name, img in cases:
        r = run_pipeline(img, cfg)
        line = f"[{name}] status={r.status}"
        if r.status == "unknown_error":
            ok = False
            line += "  ← 不允许落 unknown_error，应映射为具体失败原因"
        print(line)
    r = run_image(bad_path, cfg)  # 走 pipeline 保护入口，解码失败 → invalid_file
    print(f"[非法文件] status={r.status}  msg={r.message[:40]}")
    ok = ok and r.status == "invalid_file"
    print("--- 多边形 IoU 单元测试 ---")
    test_polygon_iou()
    ok = ok and not _failed
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
