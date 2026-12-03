# -*- coding: utf-8 -*-
"""从 train/ 分省分层切出 val/（图像级，互斥移动）——§6.2 治理动作。

背景（2026-12-03 决策）：
- test_locked 对新系统 unseen，开发期禁止用于调参 → 必须有 val；
- raw 1454 = train 1157 + test 297，无余量，val 只能从 train 切；
- 设计文档 §6.2 本就要求 train/val/test 三个互斥子目录，本脚本补齐 val。

治理约定：
- 按省份分层（比例配额 + 最大余数法凑满 val_size），seed=2026 可复现；
- **移动**（非复制）train → val，三集严格互斥；
- 移动后两侧 gt.json 用 tools/ccpd_gt.parse_filename 重新生成；
- val 用途：定位/分割调参、评分器权重扫描、失败案例分析；**禁止用于
  recognizer 训练**（训练样本在 carve 后的 train 上重新生成，
  data/char_dataset/chars 为旧项目产物、来源与本次划分关系未审计，
  只作 Plan B 模板参考——见 docs/数据说明.md）。

用法:
    python tools/split_val.py --val_size 150 --dry-run   # 先看配额表
    python tools/split_val.py --val_size 150             # 执行
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ccpd_gt import parse_filename  # noqa: E402

SEED = 2026


def provinces_of(d: Path) -> dict[str, list[str]]:
    """目录内 .jpg → {省份: [文件名]}；解析失败的文件留在 KeyError 之外。"""
    groups: dict[str, list[str]] = {}
    for p in sorted(d.glob("*.jpg")):
        r = parse_filename(p.name)
        if r is None:
            print(f"[警告] 无法解析真值，跳过: {p.name}")
            continue
        groups.setdefault(r["plate"][0], []).append(p.name)
    return groups


def allocate(groups: dict[str, list[str]], val_size: int) -> dict[str, int]:
    """比例配额 + 最大余数法：各省份按占比取整，余数给小数部分最大者。"""
    total = sum(len(v) for v in groups.values())
    raw = {p: len(v) / total * val_size for p, v in groups.items()}
    base = {p: int(v) for p, v in raw.items()}
    rem = val_size - sum(base.values())
    for p in sorted(groups, key=lambda p: raw[p] - base[p], reverse=True)[:rem]:
        base[p] += 1
    # 配额不得超过该省样本数
    for p, n in base.items():
        assert n <= len(groups[p]), f"配额超样本数: {p}"
    return base


def regen_gt(d: Path) -> int:
    gt, bad = [], 0
    for p in sorted(d.glob("*.jpg")):
        r = parse_filename(p.name)
        if r is None:
            bad += 1
            continue
        r["condition"] = "clean"
        gt.append(r)
    with open(d / "gt.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False, indent=1)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="data/ccpd_sample/train")
    ap.add_argument("--val_size", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    train = Path(args.train_dir)
    val = train.parent / "val"
    assert not val.exists() or not any(val.glob("*.jpg")), \
        f"{val} 已有图片，拒绝重复切分（val 只切一次）"

    groups = provinces_of(train)
    quota = allocate(groups, args.val_size)

    print(f"train 现有 {sum(len(v) for v in groups.values())} 张 / "
          f"{len(groups)} 省；val 配额共 {sum(quota.values())} 张")
    for p in sorted(quota):
        print(f"  {p}: {quota[p]}/{len(groups[p])}")
    if args.dry_run:
        return

    rng = random.Random(SEED)
    val.mkdir(exist_ok=True)
    moved = []
    for prov, n in sorted(quota.items()):
        for name in rng.sample(groups[prov], n):
            shutil.move(str(train / name), str(val / name))
            moved.append((name, prov))

    with open(val / "MANIFEST.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "province", "seed", "split_date"])
        for name, prov in sorted(moved):
            w.writerow([name, prov, SEED, "2026-12-03"])

    bad_train = regen_gt(train)
    bad_val = regen_gt(val)
    print(f"[完成] 移动 {len(moved)} 张 → {val}")
    print(f"gt 重生成: train 坏 {bad_train} 条, val 坏 {bad_val} 条")
    print(f"划分后: train={len(list(train.glob('*.jpg')))} "
          f"val={len(list(val.glob('*.jpg')))}")
    sys.exit(0 if not (bad_train or bad_val) else 1)


if __name__ == "__main__":
    main()
