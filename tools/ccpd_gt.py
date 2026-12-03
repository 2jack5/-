# -*- coding: utf-8 -*-
"""CCPD 文件名真值 → 设计文档 §6.2 统一 GT 结构（benchmark 唯一格式）。

统一 GT 结构（§6.2）：
    {"file": 文件名, "quad": [[x,y]×4 左上起顺时针], "plate": 车牌号, "condition": 标签}

CCPD 官方文件名 7 段（'-' 分隔，已核对官方 README）：
  ① 区域面积比  ② 水平/垂直倾角  ③ 外接框(x1&y1_x2&y2)
  ④ 车牌四顶点（官方顺序：右下、左下、左上、右上）→ 本工具转成 左上起顺时针
  ⑤ 车牌号索引序列（三张表解码，见 config 之外的 CCPD 表）  ⑥ 亮度  ⑦ 模糊度

用法:
    python tools/ccpd_gt.py --dir data/ccpd_sample/test
    python tools/ccpd_gt.py --dir data/ccpd_sample/train --condition clean
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# CCPD 官方三张表（与旧项目 parse_ccpd.py 核对一致）；'O' 为无字符占位符
PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙",
             "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵",
             "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + ["O"]
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + list("0123456789") + ["O"]


def decode_plate(code: str):
    """'0_0_22_27_27_33_16' → '皖Axxx'；含占位符 O / 位数非 7 / 越界返回 None。"""
    try:
        idx = [int(s) for s in code.split("_")]
    except ValueError:
        return None
    if len(idx) != 7:
        return None
    if not (0 <= idx[0] < len(PROVINCES)) or not (0 <= idx[1] < len(ALPHABETS)):
        return None
    if any(not (0 <= i < len(ADS)) for i in idx[2:]):
        return None
    text = PROVINCES[idx[0]] + ALPHABETS[idx[1]] + "".join(ADS[i] for i in idx[2:])
    return None if "O" in text else text


def parse_filename(name: str):
    """解析文件名，返回统一 GT dict；任一段不合法返回 None。"""
    stem = Path(name).stem
    parts = stem.split("-")
    if len(parts) < 7:
        return None
    try:
        # ② 倾角（存入 condition 备注位）
        tilt_h, tilt_v = (float(v) for v in parts[1].split("_"))
        # ③ 外接框（benchmark 汇总用）
        x1y1, x2y2 = parts[2].split("_")
        x1, y1 = (int(v) for v in x1y1.split("&"))
        x2, y2 = (int(v) for v in x2y2.split("&"))
        # ④ 四顶点：官方顺序 v1=右下, v2=左下, v3=左上, v4=右上
        verts = [tuple(int(v) for v in pair.split("&")) for pair in parts[3].split("_")]
        if len(verts) != 4:
            return None
        rb, lb, lt, rt = verts
        # → §6.2 约定：左上起顺时针（与 box_to_quad / plate_quad 同序）
        quad = [[lt[0], lt[1]], [rt[0], rt[1]], [rb[0], rb[1]], [lb[0], lb[1]]]
        # ⑤ 车牌号
        plate = decode_plate(parts[4])
        brightness, blurriness = int(parts[5]), int(parts[6])
    except (ValueError, IndexError):
        return None
    if plate is None:
        return None
    return {
        "file": name,
        "quad": quad,
        "plate": plate,
        "condition": "clean",
        # 附加信息：benchmark 可选使用
        "bbox": [x1, y1, x2, y2],
        "brightness": brightness,
        "blurriness": blurriness,
        "tilt": [tilt_h, tilt_v],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="CCPD 图片目录（文件名即真值）")
    ap.add_argument("--condition", default="clean")
    args = ap.parse_args()

    d = Path(args.dir)
    files = sorted(p.name for p in d.iterdir() if p.suffix.lower() == ".jpg")
    gt, bad = [], []
    for name in files:
        r = parse_filename(name)
        if r is None:
            bad.append(name)
        else:
            r["condition"] = args.condition
            gt.append(r)

    out = d / "gt.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False, indent=1)
    print(f"[完成] {len(gt)}/{len(files)} 张解析成功 → {out}")
    if bad:
        print(f"[警告] {len(bad)} 张解析失败，前 3 个: {bad[:3]}")
    for r in gt[:3]:
        print(f"  样例: {r['plate']}  quad={r['quad']}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
