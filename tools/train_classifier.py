# -*- coding: utf-8 -*-
"""§4.5 分类器训练（成员 C）。

首版 = 双分支 HOG-SVM（core/features.py 统一提特征）：
- 省份汉字（31 类，province_size=64）：LinearSVC + decision_function softmax 置信度
- 字母数字（34 类，alnum_size=48）：同上
设计文档主路线省份位是小 CNN——CNN 作为升级项（装 torch 后加 --branch cnn）；
本首版的作用：让整链先出真实识别指标 + 给 CNN 当消融基线。

训练/验证集来自 tools/make_char_dataset.py 的输出（图像级隔离已在其内部保证），
模型存 cfg.model_dir（models/province_svm.joblib、models/alnum_svm.joblib、meta.json），
训练日志打印并存 models/train_log.txt（提交进 07_过程记录）。

用法:
    python tools/train_classifier.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CLASSES, PROVINCES, ALNUM_CLASSES, PlateConfig
from core.features import char_feature

BRANCHES = {
    "province": {"classes": PROVINCES, "size": "province_size"},
    "alnum": {"classes": ALNUM_CLASSES, "size": "alnum_size"},
}


def load_split(root: Path, branch: str, classes: list, size: int) -> tuple:
    """{root}/{branch}/{label}/*.png → (X, y, 每类计数)。label 不在类别表则丢弃。"""
    X, y = [], []
    per = {c: 0 for c in classes}
    base = root / branch
    if not base.exists():
        return np.zeros((0, 1), np.float32), np.array([], int), per
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name not in classes:
            continue
        idx = classes.index(d.name)
        for p in d.glob("*.png"):
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            X.append(char_feature(img, size))
            y.append(idx)
            per[d.name] += 1
    return np.asarray(X, np.float32), np.asarray(y, int), per


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train_branch(branch: str, data_root: Path, out_dir: Path, cfg, log) -> dict:
    from sklearn.svm import LinearSVC

    classes = BRANCHES[branch]["classes"]
    size = getattr(cfg, BRANCHES[branch]["size"])
    Xtr, ytr, per_tr = load_split(data_root / "train", branch, classes, size)
    Xva, yva, per_va = load_split(data_root / "val", branch, classes, size)
    log(f"[{branch}] train={len(ytr)}  val={len(yva)}  特征维度={Xtr.shape[1] if len(ytr) else '-'}")
    if len(ytr) < len(classes):
        log(f"[{branch}] 样本数 < 类别数，跳过训练（数据不足）")
        return {}

    t0 = time.time()
    # 不加 StandardScaler：HOG 特征大量近零维，缩放会放大数值导致 liblinear
    # 收敛速度崩掉（实测 scaler+C=5 在 alnum 上 >3min 不出结果，裸特征 C=2 约 15s）。
    # HOG 天然 L2 归一化（block 级），量纲本身一致，无需再缩放。
    clf = LinearSVC(C=2.0, max_iter=3000, dual="auto")
    clf.fit(Xtr, ytr)
    dt = time.time() - t0

    acc_tr = float((clf.predict(Xtr) == ytr).mean()) if len(ytr) else 0.0
    acc_va = float((clf.predict(Xva) == yva).mean()) if len(yva) else float("nan")
    # 逐类 val 准确率（省份位单列统计的依据，§6.1）
    per_cls = {}
    if len(yva):
        pred = clf.predict(Xva)
        for ci, c in enumerate(classes):
            m = yva == ci
            if m.sum():
                per_cls[c] = round(float((pred[m] == ci).mean()), 3)

    model_path = out_dir / f"{branch}_svm.joblib"
    joblib.dump({"pipeline": clf, "classes": classes}, model_path)
    log(f"[{branch}] 训练 {dt:.1f}s  train_acc={acc_tr:.3f}  val_acc={acc_va:.3f}  → {model_path}")
    log(f"[{branch}] val 逐类: {json.dumps(per_cls, ensure_ascii=False)}")
    return {"train_acc": acc_tr, "val_acc": acc_va, "n_train": int(len(ytr)),
            "n_val": int(len(yva)), "per_class": per_cls,
            "samples_per_class_train": {k: v for k, v in per_tr.items() if v}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/char_dataset_made")
    ap.add_argument("--model_dir", default="")
    args = ap.parse_args()
    cfg = PlateConfig()
    out_dir = Path(args.model_dir or cfg.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = []

    def log(msg: str):
        print(msg)
        lines.append(msg)

    results = {}
    for branch in ("province", "alnum"):
        results[branch] = train_branch(branch, Path(args.data_root), out_dir, cfg, log)

    meta = {
        "type": "hog_svm_v1",
        "features": "core.features.char_feature (CLAHE+HOG, 9bins, 16x16 block)",
        "classes": {"province": PROVINCES, "alnum": ALNUM_CLASSES},
        "sizes": {"province": cfg.province_size, "alnum": cfg.alnum_size},
        "results": results,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    (out_dir / "train_log.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"meta/train_log → {out_dir}/")


if __name__ == "__main__":
    main()
