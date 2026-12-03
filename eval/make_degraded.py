# -*- coding: utf-8 -*-
"""§6.2 合成退化：程序化生成条件矩阵，真值四角点做同变换。

用法:
    python eval/make_degraded.py --src data/ccpd_sample/test \
        --out data/degraded --conditions gamma_0.3,gamma_0.5,noise_10,tilt_10,persp_mid

每个条件生成 <out>/<condition>/{图像, gt.json}，GT 结构统一（§6.2）：
    {"file", "quad": [[x,y]×4 左上起顺时针], "plate", "condition"}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def apply_gamma(img, gamma: float):
    """亮度：Gamma 变换（γ<1 变暗）。"""
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, lut), None


def apply_noise(img, sigma: float):
    """加性高斯噪声（σ=0 即清晰基准档）。"""
    if sigma <= 0:
        return img, None
    noise = np.random.normal(0, sigma, img.shape).astype("float32")
    out = np.clip(img.astype("float32") + noise, 0, 255).astype("uint8")
    return out, None


def _rot_m(center, angle):
    return cv2.getRotationMatrix2D(center, angle, 1.0)


def apply_rotate(img, quad, angle_deg: float):
    """倾斜：图像旋转，真值四角点同变换。"""
    h, w = img.shape[:2]
    M = _rot_m((w / 2, h / 2), angle_deg)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, M, (nw, nh))
    pts = cv2.transform(np.array([quad], dtype=np.float64), M)[0].tolist()
    return out, pts


def apply_perspective(img, quad, strength: float):
    """透视：四角点随机内扰 + 透视变换真值（strength≈轻度0.03 / 中度0.08）。"""
    h, w = img.shape[:2]
    rng = np.random.default_rng(42)
    jitter = np.array([[rng.uniform(-strength, strength) * w,
                        rng.uniform(-strength, strength) * h] for _ in range(4)])
    src = np.array(quad, dtype=np.float32)
    dst = (src + jitter).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w, h))
    return out, dst.tolist()


CONDITIONS = {
    # name: (函数, 参数)  —— 每维度含清晰基准档（§6.2）
    "gamma_0.3": (apply_gamma, {"gamma": 0.3}), "gamma_0.5": (apply_gamma, {"gamma": 0.5}),
    "gamma_0.7": (apply_gamma, {"gamma": 0.7}), "gamma_1.0": (apply_gamma, {"gamma": 1.0}),
    "noise_0": (apply_noise, {"sigma": 0}), "noise_5": (apply_noise, {"sigma": 5}),
    "noise_10": (apply_noise, {"sigma": 10}), "noise_20": (apply_noise, {"sigma": 20}),
    "tilt_0": (apply_rotate, {"angle_deg": 0}), "tilt_p5": (apply_rotate, {"angle_deg": 5}),
    "tilt_n5": (apply_rotate, {"angle_deg": -5}), "tilt_p10": (apply_rotate, {"angle_deg": 10}),
    "tilt_n10": (apply_rotate, {"angle_deg": -10}), "tilt_p15": (apply_rotate, {"angle_deg": 15}),
    "tilt_n15": (apply_rotate, {"angle_deg": -15}),
    "persp_light": (apply_perspective, {"strength": 0.03}),
    "persp_mid": (apply_perspective, {"strength": 0.08}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="清晰测试图目录（须含 gt.json）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS.keys()))
    args = ap.parse_args()

    with open(os.path.join(args.src, "gt.json"), "r", encoding="utf-8") as f:
        gt = json.load(f)
    gt = gt if isinstance(gt, list) else list(gt.values())

    for cond in args.conditions.split(","):
        fn, kwargs = CONDITIONS[cond]
        out_dir = os.path.join(args.out, cond)
        os.makedirs(out_dir, exist_ok=True)
        new_gt = []
        for item in gt:
            img = cv2.imdecode(np.fromfile(os.path.join(args.src, item["file"]), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None:
                continue
            out, quad = fn(img, item["quad"], **kwargs)
            fname = f"{os.path.splitext(item['file'])[0]}_{cond}.jpg"
            cv2.imencode(".jpg", out)[1].tofile(os.path.join(out_dir, fname))
            new_gt.append({"file": fname, "quad": quad or item["quad"],
                           "plate": item["plate"], "condition": cond})
        with open(os.path.join(out_dir, "gt.json"), "w", encoding="utf-8") as f:
            json.dump(new_gt, f, ensure_ascii=False, indent=1)
        print(f"{cond}: {len(new_gt)} 张 → {out_dir}")


if __name__ == "__main__":
    main()
