# -*- coding: utf-8 -*-
"""§6.3 基线：HyperLPR3 封装（来源明确，仅对比用）。

许可与修改范围写入提交目录 05_模型与来源说明；报告中明确：
"仅作对比基线，定位与分割为自主实现"（§4.5）。

两种对比口径（§6.3）：
① 识别级对比——同一批自定位+自校正的车牌图送本模块的 recognize_plate()；
② 端到端参考——run_e2e() 含 HyperLPR 自带定位，结果单独一行列出。
"""
from __future__ import annotations


class HyperLPRBaseline:
    def __init__(self):
        # TODO 成员 C：
        # from hyperlpr3 import LicensePlateCatcher
        # self.catcher = LicensePlateCatcher()
        self.catcher = None

    def recognize_plate(self, plate_img) -> tuple:
        """识别级口径：输入自定位+自校正的车牌图，返回 (text, confidence)。

        HyperLPR3 的识别模块只负责字符序列，与自训双分支同输入同口径。
        """
        raise NotImplementedError("HyperLPR3 识别级基线：成员 C 实现（core/baseline_hyperlpr.py）")

    def run_e2e(self, img_bgr) -> tuple:
        """端到端口径：输入原始车辆图，返回 (text, quad, confidence)，仅作参考。"""
        raise NotImplementedError("HyperLPR3 端到端基线：成员 C 实现（core/baseline_hyperlpr.py）")
