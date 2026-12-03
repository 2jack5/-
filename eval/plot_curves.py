# -*- coding: utf-8 -*-
"""§6.3 图表产出：matplotlib 自动出图（图题在图下，供第 5 章引用）。

用法:
    python eval/plot_curves.py --results_dir results/ --out_dir figures/
TODO：按 benchmark CSV 汇总生成
1. 定位率 vs 亮度系数；2. 整牌准确率 vs 倾斜角；3. 字符准确率 vs 噪声强度；
4. 双通道融合 vs 仅颜色 vs 仅边缘对比表；5. 自训 vs HyperLPR3 基线对比表。
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]  # 中文
matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    csvs = glob.glob(os.path.join(args.results_dir, "*.csv"))
    print(f"发现 {len(csvs)} 个 benchmark CSV → TODO 汇总出图（§6.3 五类图表）")


if __name__ == "__main__":
    main()
