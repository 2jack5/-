# -*- coding: utf-8 -*-
"""§4.5 训练数据生成（成员 C）。

切样策略（2026-12-03 定案，重要取舍，报告素材）：
- 最初版本走 segmenter 投影切分 + 均匀槽兜底，实测 alnum 训练集内准确率仅
  0.58——诊断发现**投影 run 中心在 GT 校正图上大面积错位**（200 张中仅 65 张
  7-run 中心稳定，槽 3 std=57px；字符被劈半/标签错位），标签不可信。
- GT 透视校正把车牌投到标准 440×140（GA36 版面），字符位置是**确定性的
  几何先验**，训练数据应直接按版面槽位切（与设计文档 §4.4 第 4 条
  "固定比例切分兜底"同一思想），每槽再按墨迹行范围竖向裁剪。
- 版面标定：300 张 GT-warp 平均投影 + 三张清晰图人工核对
  （docs/实验记录.md 有诊断过程）：省份字中心 x≈35，6 个字母数字字符
  中心 x≈88+62.4i（i=0..5），字符半宽 27px；分隔"·"落在 [62,80] 低谷，
  不占槽位。

图像级隔离（§6.2 红线）：train/ 目录 → train/，val/ → val/，同一原图的
所有字符永不跨集；test_locked 绝不触碰。

⚠ 旧项目 data/char_dataset/chars/ 1176 张模板默认不并入（构建来源含 raw
全池，有测试泄漏风险）；如确需 --with-templates 并披露核查结论。

字体合成（§4.5/§9.3）：31 省份简称本机中文字体渲染 + 光照/模糊/噪声/
微形变增强，解决 CCPD 省份分布不均（皖 71%）的外省字符系统性失败。

用法:
    python tools/make_char_dataset.py [--synth-per-province 60]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROVINCES, PlateConfig
from core.preprocess import load_image

# ---- GA36 版面槽位（440×140，见模块 docstring 标定说明）----
PLATE_W, PLATE_H = 440, 140
PROV_SLOT = (10, 60)                       # 省份汉字 x 区间
ALNUM_C0, ALNUM_PITCH, ALNUM_HALF = 88.0, 62.4, 27.0   # 6 个字符中心/间距/半宽
FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]


def warp_plate(img: np.ndarray, quad: list) -> np.ndarray:
    """GT 四角点（左上起顺时针）→ 透视投影到 (140, 440) 标准车牌图。"""
    src = np.array(quad, dtype=np.float32)
    dst = np.array([[0, 0], [PLATE_W, 0], [PLATE_W, PLATE_H], [0, PLATE_H]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _norm(img: np.ndarray, bg_color, out_size: int) -> np.ndarray:
    """等比缩放 + 底色 padding（与 core.segmenter._normalize_char 同契约）。"""
    from core.segmenter import _normalize_char
    return _normalize_char(img, bg_color, out_size)


def cut_chars(plate_img: np.ndarray, cfg) -> list | None:
    """GT 校正车牌图 → 7 个归一化字符图（固定版面槽位 + 墨迹竖向裁剪）。"""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rows = np.where(bw.sum(axis=1) > 0.04 * 255 * PLATE_W)[0]
    if len(rows) < 20:
        return None
    y0, y1 = max(0, rows[0] - 3), min(PLATE_H, rows[-1] + 4)
    slots = [PROV_SLOT] + [
        (int(ALNUM_C0 + ALNUM_PITCH * i - ALNUM_HALF), int(ALNUM_C0 + ALNUM_PITCH * i + ALNUM_HALF))
        for i in range(6)
    ]
    bg = np.median(plate_img[y0:y1][bw[y0:y1] == 0].reshape(-1, 3), axis=0) \
        if (bw[y0:y1] == 0).any() else None
    out = []
    for i, (a, b) in enumerate(slots):
        strip = plate_img[y0:y1, max(0, a):min(PLATE_W, b)]
        if strip.shape[1] < 10:
            return None
        out.append(_norm(strip, bg, cfg.province_size if i == 0 else cfg.alnum_size))
    return out


def build_split(src_dir: Path, out_dir: Path, split_name: str, cfg) -> tuple:
    """一个图像目录 → 字符样本（固定版面切样）。返回 (写入数, 跳过图数)。"""
    gt_path = src_dir / "gt.json"
    if not gt_path.exists():
        print(f"[跳过] {src_dir} 无 gt.json（先跑 tools/ccpd_gt.py）")
        return 0, 0
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)
    by_file = {item["file"]: item for item in gt}
    n_made, n_skip = 0, 0
    for img_path in sorted(src_dir.glob("*.jpg")):
        item = by_file.get(img_path.name)
        if item is None or len(item.get("plate", "")) != 7:
            n_skip += 1
            continue
        img = load_image(str(img_path))
        chars = cut_chars(warp_plate(img, item["quad"]), cfg)
        if chars is None or len(chars) != 7:
            n_skip += 1
            continue
        for i, ch_img in enumerate(chars):
            branch = "province" if i == 0 else "alnum"
            d = out_dir / branch / item["plate"][i]
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{split_name}_{img_path.stem}_{i}.png"), ch_img)
            n_made += 1
    print(f"[{split_name}] 样本 {n_made} 个，跳过图 {n_skip} 张 ← {src_dir}")
    return n_made, n_skip


def synth_provinces(out_dir: Path, per_province: int, seed: int = 2026) -> int:
    """字体合成省份汉字（蓝底白字 + 光照/模糊/噪声/微形变增强）。"""
    from PIL import Image, ImageDraw, ImageFont

    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    if font_path is None:
        print("[警告] 未找到中文字体，跳过字体合成")
        return 0
    font = ImageFont.truetype(font_path, 54, index=0)
    rng = np.random.default_rng(seed)
    made = 0
    for prov in PROVINCES:
        d = out_dir / "province" / prov
        d.mkdir(parents=True, exist_ok=True)
        for k in range(per_province):
            canvas = np.full((64, 64, 3), (180, 100, 40), np.uint8)   # GB 蓝牌近似 BGR
            pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(pil).text((32, 32), prov, font=font, fill=(255, 255, 255), anchor="mm")
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            gamma = rng.uniform(0.5, 1.4)                             # 光照
            img = np.clip((img / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
            if rng.random() < 0.5:                                    # 模糊
                img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
            if rng.random() < 0.4:                                    # 噪声
                img = np.clip(img.astype(np.int16)
                              + rng.normal(0, 8, img.shape).clip(-30, 30), 0, 255).astype(np.uint8)
            M = cv2.getAffineTransform(                               # 微形变
                np.array([[6, 6], [58, 6], [6, 58]], np.float32)
                + rng.uniform(-2, 2, (3, 2)).astype(np.float32),
                np.array([[6, 6], [58, 6], [6, 58]], np.float32))
            img = cv2.warpAffine(img, M, (64, 64), borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(str(d / f"synth_{k:03d}.png"), img)
            made += 1
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="data/ccpd_sample/train")
    ap.add_argument("--val_dir", default="data/ccpd_sample/val")
    ap.add_argument("--out", default="data/char_dataset_made")
    ap.add_argument("--synth-per-province", type=int, default=60)
    args = ap.parse_args()
    cfg = PlateConfig()
    out = Path(args.out)
    build_split(Path(args.train_dir), out / "train", "train", cfg)
    build_split(Path(args.val_dir), out / "val", "val", cfg)
    n = synth_provinces(out / "train", args.synth_per_province)
    print(f"[字体合成] 省份样本 {n} 个 → {out}/train/province/")


if __name__ == "__main__":
    main()
