# -*- coding: utf-8 -*-
"""全局配置（设计文档 §3 / §5.2）。

所有参数集中为 dataclass，GUI 与 eval 共用——GUI 调参 1:1 复现到实验脚本
靠的就是这里。65 类类别清单常量也定义在此：训练标签、GUI 人工核对改判
列表、benchmark 字符比对三处共用同一份，防止各写一份不一致。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field


# ---------------------------------------------------------------- 类别清单
# 31 省份简称（第 1 位）
PROVINCES = list("京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新")
assert len(PROVINCES) == 31, len(PROVINCES)

# 24 字母（无 I/O）+ 10 数字（第 2~7 位）
LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
DIGITS = list("0123456789")
ALNUM_CLASSES = LETTERS + DIGITS
assert len(ALNUM_CLASSES) == 34, len(ALNUM_CLASSES)

# 65 类全集，索引即类别 id：0~30 省份，31~64 字母数字
CLASSES = PROVINCES + ALNUM_CLASSES


# ---------------------------------------------------------------- status 枚举（§4.6，8 值固定）
class Status:
    OK = "ok"
    NO_CANDIDATE = "no_candidate"
    RECT_FAILED = "rect_failed"
    SEG_FAILED = "seg_failed"
    SEG_COUNT_ABNORMAL = "seg_count_abnormal"
    EMPTY_INPUT = "empty_input"
    INVALID_FILE = "invalid_file"
    UNKNOWN_ERROR = "unknown_error"  # try/except 兜底，携带异常消息


ALL_STATUS = [Status.OK, Status.NO_CANDIDATE, Status.RECT_FAILED, Status.SEG_FAILED,
              Status.SEG_COUNT_ABNORMAL, Status.EMPTY_INPUT, Status.INVALID_FILE,
              Status.UNKNOWN_ERROR]


# ---------------------------------------------------------------- 参数 dataclass
@dataclass
class PlateConfig:
    # ---- 预处理（§4.1）----
    max_side: int = 1280                # 缩放最大边长，输出坐标一律换算回原图
    gauss_ksize: int = 3                # 高斯去噪核（奇数）
    clahe_clip: float = 2.0             # CLAHE clipLimit
    clahe_grid: int = 8                 # CLAHE tileGridSize

    # ---- 颜色定位通道（§4.2）：HSV 蓝底色范围 ----
    h_lo: int = 100
    h_hi: int = 130
    s_lo: int = 60
    v_lo: int = 60
    color_morph_ksize: int = 15         # 颜色通道闭运算水平核宽（高固定 3）

    # ---- 边缘定位通道（§4.2）----
    edge_thresh: int = 0                # Sobel 二值化阈值，0 = 自动 Otsu
    edge_morph_ksize: int = 25          # 边缘通道膨胀水平核宽
    enable_edge_channel: bool = True    # 边缘通道开关（§6.3 单/双通道对比实验用）
    dedup_prefer_color: bool = True     # 候选去重冲突时优先保留颜色通道候选（val 实验：边缘大噪声框挤掉颜色框会拉低 Top-1）
    edge_grad_xy: bool = True           # Sobel 取 |Sx| 与 |Sy| 较大者（val 实验：倾斜字符竖条纹变斜，纯 Sx 漏检；IoU≥0.7 +16.7pp）
    morph_union_vertical: bool = False  # 形态学补垂直核：中低角度倾斜车牌水平核连接失败时的增强（实验开关）
    edge_grad_xy: bool = False          # Sobel 取 |Sx| 与 |Sy| 较大者（倾斜字符竖条纹变斜时的增强，实验开关）

    # ---- 候选评分器（§4.2）：不写死 3:1 的关键 ----
    min_area_ratio: float = 0.001       # 候选面积占整图比例下限
    max_area_ratio: float = 0.15        # 上限
    aspect_lo: float = 2.0              # 宽高比区间 [2.0, 4.5]，远离 3.0 扣分不一票否决
    aspect_hi: float = 4.5
    w_color: float = 0.45               # 评分权重：蓝色占比（val 扫描 2026-12-03：最特异信号）
    w_edge: float = 0.25                # 评分权重：边缘密度
    w_aspect: float = 0.20              # 评分权重：宽高比
    w_area: float = 0.10                # 评分权重：面积占比

    # ---- 校正（§4.3）----
    tilt_persp_thresh: float = 10.0     # 倾斜角大于此值走四角点透视校正
    plate_w: int = 440                  # 标准车牌尺寸（蓝牌 440mm×140mm → 22:7）
    plate_h: int = 140

    # ---- 字符分割（§4.4）----
    char_v_lo: int = 110                # 白色字符掩码 V 下限（HSV 主路径）
    char_s_hi: int = 140                # 白色字符掩码 S 上限（S 高 = 蓝底）
    char_min_h_ratio: float = 0.4       # 字符高度 / 车牌高度 合理比例
    char_max_w_ratio: float = 0.6       # 字符宽度 / 车牌宽度 上限
    province_size: int = 64             # 省份汉字位归一化尺寸
    alnum_size: int = 48                # 字母数字位归一化尺寸

    # ---- 识别（§4.5）----
    model_dir: str = "models"           # 训练好的分类器存放目录

    # ---------------- 参数组序列化（§5.2 参数组保存/加载） ----------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "PlateConfig":
        cfg = cls()
        for k, v in json.loads(text).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def save_group(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load_group(cls, path: str) -> "PlateConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())
