# -*- coding: utf-8 -*-
"""§6.2/6.3 批量评测：定位率 / 字符准确率 / 整牌准确率。

定位评测骨架期用 --stage locate（char/整牌指标依赖后续模块，full 模式下自然为 0）。

用法:
    python eval/run_benchmark.py --data_dir data/degraded/gamma_0.3 --out results.csv

GT 格式（§6.2 统一结构，benchmark 只认这一种）:
    {"file": 文件名, "quad": [[x,y]×4 左上起顺时针], "plate": 车牌号, "condition": 标签}

要点：
- 定位率用四点多边形 IoU ≥ 0.7（同时统计 ≥0.5），数据源为 PlateResult.plate_quad；
- 字符/整牌指标以"定位成功"为门槛（plate_quad 存在），分割/识别失败计 0 字符、不从分母剔除——
  防 status==ok 条件化带来的幸存者偏差（B 类鲁棒性评价依赖该口径）；
- 训练/测试图像级隔离（§6.2），本脚本只读测试目录；
- 单图全流程 < 1s（§9.7），297 张锁定测试集（§6.2 定案，见 docs/数据说明.md）每个条件档全量跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PlateConfig
from core.pipeline import run_image
from eval.metrics import polygon_iou

IOU_STRICT = 0.7
IOU_LOOSE = 0.5


def load_gt(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    if isinstance(gt, list):  # list[dict] → {file: dict}
        gt = {item["file"]: item for item in gt}
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="测试图目录")
    ap.add_argument("--gt", default="", help="GT JSON 文件（缺省 = data_dir/gt.json）")
    ap.add_argument("--out", default="benchmark_result.csv", help="输出 CSV")
    ap.add_argument("--stage", default="full", choices=["full", "locate", "rectify", "segment", "recognize"],
                    help="跑到的阶段；骨架期定位评测用 locate（run_pipeline stage 截断）")
    args = ap.parse_args()

    gt_path = args.gt or os.path.join(args.data_dir, "gt.json")
    gt = load_gt(gt_path)
    cfg = PlateConfig()

    rows, n_loc_strict, n_loc_loose, n_char, n_total_char, n_plate = [], 0, 0, 0, 0, 0
    t_all = 0.0
    for fname, item in sorted(gt.items()):
        fpath = os.path.join(args.data_dir, fname)
        if not os.path.exists(fpath):
            continue
        t0 = time.time()
        r = run_image(fpath, cfg, stage=args.stage)
        t_all += time.time() - t0

        iou = 0.0
        if r.plate_quad and item.get("quad"):
            iou = polygon_iou(r.plate_quad, item["quad"])
        located_strict = iou >= IOU_STRICT
        located_loose = iou >= IOU_LOOSE
        n_loc_strict += located_strict
        n_loc_loose += located_loose

        gt_plate = item.get("plate", "")
        pred = r.text or ""
        # 字符/整牌口径（§6.1）：以"定位成功"为门槛，而非 status==ok——
        # 定位成功但分割/识别失败的样本计 0 字符，不得从分母剔除（幸存者偏差）
        located = r.plate_quad is not None
        char_correct = ""
        if gt_plate and located:
            char_correct = sum(a == b for a, b in zip(pred, gt_plate))
            n_total_char += len(gt_plate)
            n_char += char_correct
            n_plate += int(pred == gt_plate)

        rows.append({
            "file": fname, "condition": item.get("condition", ""),
            "status": r.status, "iou": round(iou, 4),
            "loc_strict": int(located_strict), "loc_loose": int(located_loose),
            "gt_plate": gt_plate, "pred": pred,
            "char_correct": char_correct,
            "time_ms": round((time.time() - t0) * 1000, 1),
        })

    n = len(rows)
    summary = {
        "images": n,
        "定位率(IoU>=0.7)": round(n_loc_strict / n, 4) if n else None,
        "定位率(IoU>=0.5)": round(n_loc_loose / n, 4) if n else None,
        "字符准确率": round(n_char / n_total_char, 4) if n_total_char else None,
        "整牌准确率": round(n_plate / n, 4) if n else None,
        "平均耗时ms": round(t_all / n * 1000, 1) if n else None,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐图结果 → {args.out}")


if __name__ == "__main__":
    main()
