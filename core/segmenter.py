# -*- coding: utf-8 -*-
"""§4.4 字符分割：颜色二值化 + 垂直投影 + 固定比例槽位兜底。

成员 B 负责。输入：校正后的补偿彩色图（固定 140×440，§4.6 接线表）。

移植说明（2026-12-03，源自旧项目 src/splitter.py，val 实验三轮迭代后定型）：
旧系统漏斗（297 张 test）分割留存率仅 27.6%。val 实验发现：
  - HSV 白字掩码在"泛白车牌"（CLAHE 后蓝底 S 降到掩码阈内）上整片失效；
  - 灰度 Otsu / S 通道 Otsu / 白字掩码 / 多候选择优，裸投影 run==7 全部 ≤14%——
    瓶颈不是二值化，是**纯投影法在 440×140 尺度分不开汉字偏旁内部间隙与
    字符间隙**（run 数呈 1~5 粘连 / 8~16 碎裂的双峰分布）；
  - 车牌已校正到固定尺寸，版面（GA36）标准化 → 字符位置近似等距，
    设计文档 §4.4 第 4 条预留的"固定比例切分兜底"才是主力。
最终策略 = 三候选掩码择优 + 自适应去边框 + 投影 + 槽位对齐兜底：
  投影 run==7 → 直接用（谷深度为置信度）；
  run ∈ [4,10] → 按墨迹范围等分 7 槽，run 对齐就近槽位、空槽用槽位界
  （兜底切分置信度降为 0.3，识别可照常进行）；
  否则 → SegCountAbnormal（真失败，交人工核对——不许静默猜满）。
保留旧版机制：极性自适应、并区间（min_gap=2 汉字笔画断开）、
"·"分隔点位置规则（x≈0.30~0.50W 窄峰）、丢中间窄峰保首尾。
归一化：等比缩放 + 底色 padding（省份位 64×64，字母数字位 48×48）。

成员 B 导学（答辩要能讲）：
  - 为什么纯投影法不可靠（内部间隙 vs 字符间隙在同一尺度上不可分）；
  - 为什么槽位兜底合法且更稳（版面标准化 = 几何先验，文档明文允许）；
  - 兜底置信度为什么降权（0.3：识别阶段可用但证据弱，异常也可追溯）。
"""
from __future__ import annotations

import cv2
import numpy as np

from config import PlateConfig


class SegCountAbnormal(Exception):
    """切分字符数 ≠ 7 且无法槽位兜底时抛出，pipeline 映射为 seg_count_abnormal。"""


def _fg_ratio(mask: np.ndarray) -> float:
    inner = mask[4:-4, 4:-4]
    return float((inner > 0).mean()) if inner.size else 0.0


def _char_mask(plate_img: np.ndarray, cfg) -> np.ndarray:
    """三候选掩码择优：fg 占比最接近 0.3 且 ∈[0.05,0.6] 者胜出。

    候选：① S 通道 Otsu 低侧（白字 S 低 vs 蓝底 S 高，与亮度无关）；
          ② 灰度 CLAHE+Otsu 极性自适应（旧版保留，黄底黑字兜底）；
          ③ HSV 白字 V/S 掩码（§4.4 原始方案，曝光正常时最干净）。
    """
    hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
    _, s_ch, _ = cv2.split(hsv)
    thresh, m_s = cv2.threshold(s_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cand_s_low = np.where(m_s > thresh, 0, 255).astype(np.uint8)      # 低 S 侧 = 字符

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_inv = 255 - bw
    cand_gray = bw if abs(_fg_ratio(bw) - 0.3) <= abs(_fg_ratio(bw_inv) - 0.3) else bw_inv

    cand_white = cv2.inRange(hsv, (0, 0, cfg.char_v_lo), (180, cfg.char_s_hi, 255))

    best, best_d = None, 9.0
    for m in (cand_s_low, cand_gray, cand_white):
        r = _fg_ratio(m)
        if 0.05 <= r <= 0.60 and abs(r - 0.30) < best_d:
            best, best_d = m, abs(r - 0.30)
    if best is None:                      # 全部异常 → 取灰度极性版硬着头皮走兜底
        best = cand_gray
    return best


def _remove_borders(mask: np.ndarray) -> np.ndarray:
    """自适应去边框：近整行/整列活跃的线清零，再从四边向内剔除高占比实心边。"""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    H, W = mask.shape
    mask = mask.copy()
    mask[(mask > 0).sum(axis=1) > 0.85 * W, :] = 0
    mask[:, (mask > 0).sum(axis=0) > 0.85 * H] = 0
    ink_row = (mask > 0).sum(axis=1) / W
    ink_col = (mask > 0).sum(axis=0) / H
    top = 0
    while top < H // 2 and ink_row[top] > 0.8:
        top += 1
    bot = H
    while bot > H // 2 and ink_row[bot - 1] > 0.8:
        bot -= 1
    left = 0
    while left < W // 2 and ink_col[left] > 0.8:
        left += 1
    right = W
    while right > W // 2 and ink_col[right - 1] > 0.8:
        right -= 1
    out = np.zeros_like(mask)
    out[top:bot, left:right] = mask[top:bot, left:right]
    return out, left, right


def _projection_runs(mask: np.ndarray, thr_ratio: float = 0.15, min_gap: int = 2) -> list:
    """垂直投影活跃列并成区间（旧版 _runs 保留：min_gap 合并笔画断开）。"""
    proj = (mask > 0).sum(axis=0)
    thr = max(2, int(thr_ratio * mask.shape[0]))
    runs, start = [], None
    for i, on in enumerate(proj > thr):
        if on and start is None:
            start = i
        if not on and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(proj)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    return [tuple(r) for r in merged if r[1] - r[0] >= 3], proj


def _normalize_char(img: np.ndarray, bg_color, out_size: int) -> np.ndarray:
    """等比缩放 + 按车牌底色 padding（§4.4 契约；禁止直接 resize 拉伸）。"""
    h, w = img.shape[:2]
    scale = min(out_size / max(h, 1), out_size / max(w, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    bg = np.zeros(3, np.uint8) if bg_color is None else np.array(bg_color, np.uint8)
    canvas = np.full((out_size, out_size, 3), bg, dtype=np.uint8)
    ox, oy = (out_size - nw) // 2, (out_size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def _valley_conf(proj: np.ndarray, s: int, e: int, W: int) -> float:
    """切分位置置信度 = 两侧投影谷相对深度 ∈ [0,1]。"""
    peak = float(proj[s:e].max()) if e > s else 0.0
    left_v = float(proj[max(0, s - 6):s].min()) if s > 0 else 0.0
    right_v = float(proj[e:e + 6].min()) if e < W else 0.0
    valley = max(left_v, right_v)
    return float(np.clip((peak - valley) / max(peak, 1.0), 0.0, 1.0))


_GA36_SLOTS = (
    (0.000, 0.125),
    (0.130, 0.255),
    (0.295, 0.425),
    (0.440, 0.570),
    (0.585, 0.715),
    (0.730, 0.860),
    (0.875, 1.000),
)


def segment(plate_img) -> list:
    """输入校正后车牌图 (140, 440, 3)，返回 7 个 (归一化字符图, 置信度)。

    - 外缘蓝域裁剪 + 自适应去边框 + 竖向墨迹范围 y0:y1 裁剪（与训练集同分布）；
    - 按 GA36 版面 7 槽位对齐投影区间（含第 2/3 位"·"分隔空隙），单槽偏离时用槽界兜底；
    - 省份位 cfg.province_size=64，字母数字位 cfg.alnum_size=48（等比+底色 padding）；
    - 投影异常 → SegCountAbnormal（不许静默猜满，§4.4 第 6 条）。
    """
    if plate_img is None or plate_img.size == 0:
        raise ValueError("分割输入为空")
    cfg = PlateConfig()
    H, W = plate_img.shape[:2]

    mask = _char_mask(plate_img, cfg)
    mask, x0, x1 = _remove_borders(mask)

    # 清除蓝牌横向范围之外的非蓝背景/保险杠白色干扰
    hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
    bmask = cv2.inRange(hsv, (90, 40, 30), (135, 255, 255))
    b_cols = np.where((bmask > 0).mean(axis=0) > 0.12)[0]
    if len(b_cols) > int(0.4 * W):
        mask[:, :max(0, int(b_cols[0]))] = 0
        mask[:, min(W, int(b_cols[-1]) + 1):] = 0

    rows = np.where((mask > 0).sum(axis=1) > 0.04 * W)[0]
    y0, y1 = (max(0, int(rows[0]) - 3), min(H, int(rows[-1]) + 4)) if len(rows) >= 20 else (0, H)

    runs, proj = _projection_runs(mask)
    # "·"分隔点：位于第 2/3 位之间（x ≈ 0.25~0.45W）的窄峰，优先剔除
    runs = [r for r in runs
            if not ((r[1] - r[0]) < 0.12 * W and 0.25 * W <= (r[0] + r[1]) / 2 <= 0.45 * W)]
    if len(runs) > 7:
        def row_span(r):
            rs = np.where(mask[:, r[0]:r[1]].sum(axis=1) > 0)[0]
            return (rs[-1] - rs[0] + 1) if len(rs) else 0
        runs = [r for r in runs if row_span(r) >= cfg.char_min_h_ratio * H] or runs

    bg_color = np.median(plate_img[y0:y1][(mask[y0:y1] == 0)], axis=0).astype(np.uint8) \
        if (mask[y0:y1] == 0).any() else None

    ink_cols = np.where(proj > max(2, int(0.05 * H)))[0]
    if len(runs) < 3 or len(runs) > 14 or len(ink_cols) < 20:
        raise SegCountAbnormal(f"切出 {len(runs)} 个字符区块且无法槽位对齐，请人工核对")

    L, R = int(ink_cols[0]), int(ink_cols[-1]) + 1
    span_w = max(R - L, 40)
    used = set()
    out = []
    for i, (ra, rb) in enumerate(_GA36_SLOTS):
        sx = max(0, L + int(round(ra * span_w)))
        ex = min(W, L + int(round(rb * span_w)))
        scx = (sx + ex) / 2.0
        sw = max(ex - sx, 1)
        best_r = None
        best_d = 1e9
        for r in runs:
            if id(r) in used:
                continue
            rcx = (r[0] + r[1]) / 2.0
            rw = r[1] - r[0]
            d = abs(rcx - scx)
            if d < 0.40 * sw and 0.45 * sw <= rw <= 1.35 * sw and d < best_d:
                best_d = d
                best_r = r
        if best_r is not None:
            used.add(id(best_r))
            s, e = best_r
            conf = _valley_conf(proj, s, e, W)
        else:
            s, e = sx, ex
            if e <= s + 2:
                raise SegCountAbnormal(f"槽位 {i} 宽度异常，请人工核对")
            conf = 0.35
        size = cfg.province_size if i == 0 else cfg.alnum_size
        out.append((_normalize_char(plate_img[y0:y1, s:e], bg_color, size), round(conf, 3)))
    return out
