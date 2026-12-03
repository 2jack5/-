# -*- coding: utf-8 -*-
"""§4.4 字符分割：颜色二值化 + 垂直投影 + 连通域过滤。

成员 B 负责。输入：校正后的补偿彩色图（HSV 取白色字符掩码，§4.6 接线表）。

要点（§4.4）：
1. 在校正图 HSV 空间取"白色字符"掩码，不用灰度 Otsu（低光照下蓝底变暗灰，双峰假设失效）
2. 剔除"·"点分隔符：按位置区间 + 小面积/宽高比规则
3. 字符数 ≠ 7 → 抛 SegCountAbnormal（pipeline 映射 seg_count_abnormal，不得静默猜满）
4. 归一化：等比缩放 + 灰边 padding（省份位 64×64，字母数字位 48×48），不得直接 resize 拉伸
"""
from __future__ import annotations


class SegCountAbnormal(Exception):
    """切分字符数 ≠ 7 时抛出，pipeline 映射为 seg_count_abnormal。"""


def segment(plate_img) -> list:
    """输入校正后车牌图 (plate_h, plate_w, 3)，返回 7 个归一化字符图列表。

    每个元素: (char_img, seg_conf)——char_img 已按位置归一化
    （第 1 位省份 province_size，2~7 位 alnum_size），seg_conf 为投影谷深度。
    """
    raise NotImplementedError("字符分割：成员 B 实现（core/segmenter.py）")
