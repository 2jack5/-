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

from config import ALNUM_CLASSES, PROVINCES, PlateConfig
from core.preprocess import load_image, preprocess
from core import locator, rectify, segmenter
from eval.metrics import polygon_iou

# ---- GA36 版面槽位（单一来源 config.py；2026-12-05 实测重标定 c0=87.0/pitch=62.2）----
from config import (ALNUM_C0, ALNUM_HALF, ALNUM_PITCH, PLATE_H, PLATE_W,
                    PROV_SLOT, ga36_centers)

_CENTERS = ga36_centers()   # [35.0, 87.0, 149.2, 211.4, 273.6, 335.8, 398.0]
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


def cut_chars(plate_img: np.ndarray, cfg, jitter: bool = False,
              rng: np.random.Generator | None = None) -> list | None:
    """GT 校正车牌图 → 7 个归一化字符图（固定版面槽位 + 墨迹竖向裁剪）。

    jitter=True（仅训练切样用，val 保持干净）：窗口随机平移 ±8px、宽度
    ±3px、条带 ±2.5° 旋转——真实推理时车牌校正总有残余偏差，训练样本
    全部完美对齐会使识别器对偏移零容忍（实测：定位 IoU<0.7 的样本字符
    准确率 21%，GT 板上限 77.6%）。
    """
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rows = np.where(bw.sum(axis=1) > 0.04 * 255 * PLATE_W)[0]
    if len(rows) < 20:
        return None
    y0, y1 = max(0, rows[0] - 3), min(PLATE_H, rows[-1] + 4)
    slots = [PROV_SLOT] + [
        (ALNUM_C0 + ALNUM_PITCH * i - ALNUM_HALF, ALNUM_C0 + ALNUM_PITCH * i + ALNUM_HALF)
        for i in range(6)
    ]
    bg = np.median(plate_img[y0:y1][bw[y0:y1] == 0].reshape(-1, 3), axis=0) \
        if (bw[y0:y1] == 0).any() else None
    out = []
    for i, (a, b) in enumerate(slots):
        if jitter:
            dx = float(rng.uniform(-8, 8))
            dw = float(rng.uniform(-3, 3))
            a, b = a + dx - dw / 2, b + dx + dw / 2
        strip = plate_img[y0:y1, max(0, int(a)):min(PLATE_W, int(b))]
        if strip.shape[1] < 10:
            return None
        if jitter and rng.random() < 0.5:
            ang = float(rng.uniform(-2.5, 2.5))
            h, w = strip.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            strip = cv2.warpAffine(strip, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out.append(_norm(strip, bg, cfg.province_size if i == 0 else cfg.alnum_size))
    return out


def build_split(src_dir: Path, out_dir: Path, split_name: str, cfg,
                jitter: bool = False) -> tuple:
    """一个图像目录 → 字符样本（固定版面切样）。返回 (写入数, 跳过图数)。

    jitter 仅对 train 生效（val 保持干净样本以获得诚实的验证指标）。
    """
    rng = np.random.default_rng(2029 if jitter else 0)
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
        chars = cut_chars(warp_plate(img, item["quad"]), cfg,
                          jitter=jitter, rng=rng)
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
    return _synth_charset(out_dir / "province", PROVINCES, 64, 52, per_province, seed)


def synth_alnum(out_dir: Path, per_char: int, seed: int = 2027) -> int:
    """字体合成字母数字（补足 Q/W/U/T 等稀缺字母样本）。"""
    return _synth_charset(out_dir / "alnum", ALNUM_CLASSES, 48, 38, per_char, seed)


def _synth_charset(branch_dir: Path, charset: list, img_size: int, font_px: int,
                   per_char: int, seed: int, per_override: dict | None = None) -> int:
    from PIL import Image, ImageDraw, ImageFont

    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    if font_path is None or (per_char <= 0 and not per_override):
        if font_path is None:
            print("[警告] 未找到中文字体，跳过字体合成")
        return 0
    font = ImageFont.truetype(font_path, font_px, index=0)
    rng = np.random.default_rng(seed)
    made = 0
    for ch in charset:
        per = per_override.get(ch, per_char) if per_override is not None else per_char
        if per <= 0:
            continue
        d = branch_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        base = _count_synth(d)
        for k in range(per):
            # 随机蓝底深浅变化，覆盖曝光强弱
            b = int(rng.integers(140, 215))
            g = int(rng.integers(70, 125))
            r = int(rng.integers(15, 65))
            canvas = np.full((img_size, img_size, 3), (b, g, r), np.uint8)
            pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
            ImageDraw.Draw(pil).text(
                (img_size // 2 + dx, img_size // 2 + dy),
                ch, font=font, fill=(245, 245, 245), anchor="mm",
            )
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            gamma = rng.uniform(0.45, 1.5)
            img = np.clip((img / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
            if rng.random() < 0.5:
                img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
            if rng.random() < 0.4:
                img = np.clip(
                    img.astype(np.int16) + rng.normal(0, 8, img.shape).clip(-30, 30), 0, 255
                ).astype(np.uint8)
            m0 = int(round(img_size * 0.10))
            m1 = img_size - m0
            src_tri = np.array([[m0, m0], [m1, m0], [m0, m1]], np.float32)
            dst_tri = src_tri + rng.uniform(-2.5, 2.5, (3, 2)).astype(np.float32)
            M = cv2.getAffineTransform(src_tri, dst_tri)
            img = cv2.warpAffine(img, M, (img_size, img_size), borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(str(d / f"synth_{base + k:03d}.png"), img)
            made += 1
    return made


def build_pipeline_split(src_dir: Path, out_dir: Path, cfg, min_iou: float = 0.55) -> tuple:
    """任务书 C2：从训练集走真实 locator→rectify→segmenter 路径采同分布样本（严禁触碰 val/test）。"""
    gt_path = src_dir / "gt.json"
    if not gt_path.exists():
        return 0, 0
    with open(gt_path, encoding="utf-8") as f:
        by_file = {item["file"]: item for item in json.load(f)}
    n_made, n_plates = 0, 0
    for img_path in sorted(src_dir.glob("*.jpg")):
        item = by_file.get(img_path.name)
        if item is None or len(item.get("plate", "")) != 7:
            continue
        img = load_image(str(img_path))
        pp = preprocess(img, cfg)
        cands = locator.locate(pp.clahe, pp.gray, cfg)
        if not cands:
            continue
        best = cands[0]
        quad_orig = [[x / pp.scale, y / pp.scale] for x, y in best.quad] if best.quad else None
        if not quad_orig or polygon_iou(quad_orig, item["quad"]) < min_iou:
            continue
        try:
            plate_img, _, _ = rectify.rectify(pp.clahe, best.box, cfg, quad_hint=best.quad)
            chars = segmenter.segment(plate_img)
        except Exception:
            continue
        n_plates += 1
        for i, (ch_img, _) in enumerate(chars):
            branch = "province" if i == 0 else "alnum"
            d = out_dir / branch / item["plate"][i]
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"pipe_{img_path.stem}_{i}.png"), ch_img)
            n_made += 1
    print(f"[pipeline同分布] 采自 {n_plates} 张合格定位板 → {n_made} 个字符样本")
    return n_made, n_plates


def augment_gt_split(train_out_dir: Path, seed: int = 2028,
                     weak_times: dict | None = None) -> int:
    """对 train_out_dir 下的 GT 切图做轻度仿射/亮度增强（仅用于 train 集）。

    weak_times: {类别: 额外增强份数}——弱类真实样本多复制几份增强
    （真实分布，无字体失配；2026-12-05 实测字体合成对弱字母类迁移有限）。
    文件名 aug{i}_ 前缀区分份数，重跑不覆盖。
    """
    rng = np.random.default_rng(seed)
    made = 0
    for branch in ("province", "alnum"):
        bdir = train_out_dir / branch
        if not bdir.exists():
            continue
        for cdir in sorted(bdir.iterdir()):
            if not cdir.is_dir():
                continue
            times = 1 + int((weak_times or {}).get(cdir.name, 0))
            gt_files = sorted(cdir.glob("train_*.png"))
            for p in gt_files:
                img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                m0, m1 = int(w * 0.12), int(w * 0.88)
                for t in range(times):
                    src = np.array([[m0, m0], [m1, m0], [m0, m1]], np.float32)
                    dst = src + rng.uniform(-2.5, 2.5, (3, 2)).astype(np.float32)
                    aug = cv2.warpAffine(img, cv2.getAffineTransform(src, dst), (w, h),
                                         borderMode=cv2.BORDER_REPLICATE)
                    gamma = rng.uniform(0.60, 1.40)
                    aug = np.clip((aug / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
                    if rng.random() < 0.3:
                        aug = cv2.GaussianBlur(aug, (3, 3), rng.uniform(0.3, 0.9))
                    prefix = "aug_" if t == 0 else f"aug{t + 1}_"
                    cv2.imwrite(str(cdir / f"{prefix}{p.name}"), aug)
                    made += 1
    print(f"[GT增强] 新增 {made} 个字符样本")
    return made


def _count_real(branch_dir: Path, cls: str) -> int:
    """该类已有的真实/增强/管线样本数（排除 synth_*，合成数另算）。"""
    d = branch_dir / cls
    if not d.exists():
        return 0
    return sum(1 for p in d.glob("*.png") if not p.name.startswith("synth_"))


def _count_synth(d: Path) -> int:
    """已有合成样本数（重跑时编号顺延，避免覆盖）。"""
    return sum(1 for p in d.glob("synth_*.png")) if d.exists() else 0


def synth_adaptive(branch_dir: Path, charset: list, img_size: int, font_px: int,
                   target: int, seed: int) -> int:
    """弱类自适应补合成：每类补到 target（现有真实/增强/管线样本不足的差额）。

    依据（2026-12-05 类级诊断）：val+test GT 板上字母 T 32%/Q 38%/W 47%/U 52%
    系统性偏低——真实样本仅 ~110-190/类（强类 700-1600），统一 100 张合成
    补不平；中文蓝牌第 2 位必为字母、第 3/4 位字母概率高，弱字母类直接
    拉低"第 3/4 位"逐位准确率（分布假象）。
    """
    made = 0
    per = {}
    for ch in charset:
        have = _count_real(branch_dir, ch)
        per[ch] = int(max(0, target - have))
    n = _synth_charset(branch_dir, charset, img_size, font_px, 0, seed,
                       per_override=per)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="data/ccpd_sample/train")
    ap.add_argument("--val_dir", default="data/ccpd_sample/val")
    ap.add_argument("--out", default="data/char_dataset_made")
    ap.add_argument("--target-per-class", type=int, default=600,
                    help="弱类自适应合成的目标样本数（真实+增强+管线+合成）")
    ap.add_argument("--no-pipeline", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    args = ap.parse_args()
    cfg = PlateConfig()
    out = Path(args.out)
    build_split(Path(args.train_dir), out / "train", "train", cfg, jitter=True)
    build_split(Path(args.val_dir), out / "val", "val", cfg)
    if not args.no_pipeline:
        build_pipeline_split(Path(args.train_dir), out / "train", cfg)
    if not args.no_aug:
        # 弱类多份增强（真实分布）：类级诊断（docs/实验记录）显示 T/Q/W/U/M/L 等
        # 真实样本 <220/类，是 GT 板逐位准确率偏低的主因；字体合成迁移有限，
        # 改为弱类真实样本 ×3 增强。
        weak = {c for c in ALNUM_CLASSES if _count_real(out / "train" / "alnum", c) < 250}
        weak |= {c for c in PROVINCES if _count_real(out / "train" / "province", c) < 150}
        print(f"[弱类多份增强] {sorted(weak)}")
        augment_gt_split(out / "train", weak_times={c: 2 for c in weak})
    # 先算好每个类还缺多少，再一次合成（自适应：弱类多补、强类不补）
    total_alnum = {c: _count_real(out / "train" / "alnum", c) for c in ALNUM_CLASSES}
    total_prov = {c: _count_real(out / "train" / "province", c) for c in PROVINCES}
    per_alnum = {c: max(0, args.target_per_class - n) for c, n in total_alnum.items()}
    per_prov = {c: max(0, args.target_per_class - n) for c, n in total_prov.items()}
    na_ = _synth_charset(out / "train" / "alnum", ALNUM_CLASSES, cfg.alnum_size, 38,
                         0, 2027, per_override=per_alnum)
    np_ = _synth_charset(out / "train" / "province", PROVINCES, cfg.province_size, 52,
                         0, 2026, per_override=per_prov)
    print(f"[字体合成-自适应] 省份 {np_} 个 + 字母数字 {na_} 个 → {out}/train/")
    weak = sorted(per_alnum.items(), key=lambda kv: -kv[1])[:6]
    print(f"  补得最多的字母数字类: {weak}")


if __name__ == "__main__":
    main()
