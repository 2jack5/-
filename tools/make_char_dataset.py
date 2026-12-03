# -*- coding: utf-8 -*-
"""§4.5 训练数据生成（成员 C）。

1. CCPD 车牌裁剪图按真值切字符 → 自动生成标注样本（主要来源）；
2. 字体合成补省份汉字：31 个省份简称用思源黑体（SIL OFL）渲染
   + 随机光照/模糊/噪声/形变增强——解决 CCPD 省份分布不均的外省字符系统性失败。

输出 data/char_dataset/{province,alnum}/{类别id}/xxx.jpg，
按 §6.2 图像级划分（同一原图的字符只落同一侧），另留 ≥10% 验证集。
TODO 成员 C 实现。
"""
from __future__ import annotations


def main():
    raise NotImplementedError("训练数据生成：成员 C 实现（tools/make_char_dataset.py）")


if __name__ == "__main__":
    main()
