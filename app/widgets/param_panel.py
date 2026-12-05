# -*- coding: utf-8 -*-
"""param_panel：参数区（§5.1 底栏 / §5.2 参数交互）。

≥2 个有算法意义的参数：HSV 底色范围、边缘二值化阈值、形态学核大小、
最小候选面积、评分权重；加参数组保存/加载（§5.2）。
任一参数变化发 config_changed 信号 → 主窗口 300ms 防抖后重跑。
"""
from __future__ import annotations

from dataclasses import fields

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QLabel, QMessageBox, QPushButton, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)


class ParamPanel(QWidget):
    config_changed = Signal()

    _FIELDS = [  # (属性名, 标签, 最小值, 最大值, 步长, 是否浮点)
        ("h_lo", "H 下限", 0, 180, 1, False),
        ("h_hi", "H 上限", 0, 180, 1, False),
        ("s_lo", "S 下限", 0, 255, 1, False),
        ("v_lo", "V 下限", 0, 255, 1, False),
        ("edge_thresh", "边缘阈值(0=Otsu)", 0, 255, 1, False),
        ("color_morph_ksize", "颜色核宽", 3, 51, 2, False),
        ("edge_morph_ksize", "边缘核宽", 3, 81, 2, False),
        ("min_area_ratio", "最小面积比", 0.0001, 0.05, 0.001, True),
        ("w_color", "权重:蓝占比", 0.0, 1.0, 0.05, True),
        ("w_edge", "权重:边缘密度", 0.0, 1.0, 0.05, True),
    ]

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self._editors = {}
        for name, label, lo, hi, step, is_float in self._FIELDS:
            box = QDoubleSpinBox() if is_float else QSpinBox()
            box.setRange(lo, hi)
            box.setSingleStep(step)
            if is_float:
                box.setDecimals(4)
                box.setValue(float(getattr(cfg, name)))
            else:
                box.setValue(int(getattr(cfg, name)))
            box.valueChanged.connect(self._on_change)
            self._editors[name] = box
            w = QLabel(label)
            w.setToolTip(name)
            row.addWidget(w)
            row.addWidget(box)
        lay.addLayout(row)

        btn_row = QHBoxLayout()
        btn_save = QPushButton("保存参数组")
        btn_load = QPushButton("加载参数组")
        btn_save.clicked.connect(self._save_group)
        btn_load.clicked.connect(self._load_group)
        btn_row.addWidget(btn_save)
        btn_row.addWidget(btn_load)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

    def _on_change(self):
        for name, box in self._editors.items():
            val = box.value()
            cur = getattr(self.cfg, name)
            setattr(self.cfg, name, float(val) if isinstance(cur, float) else int(val))
        self.config_changed.emit()

    def _save_group(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存参数组", "param_group.json", "JSON (*.json)")
        if path:
            try:
                self.cfg.save_group(path)
            except Exception as e:
                QMessageBox.warning(self, "保存失败", f"无法保存参数组: {e}")

    def _load_group(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载参数组", "", "JSON (*.json)")
        if path:
            try:
                loaded = type(self.cfg).load_group(path)
            except Exception as e:
                QMessageBox.warning(self, "加载失败", f"无法加载参数组: {e}")
                return
            # 原地同步所有字段，保证与 MainWindow.cfg 共享同一实例
            for f in fields(self.cfg):
                setattr(self.cfg, f.name, getattr(loaded, f.name))
            for name, box in self._editors.items():
                box.blockSignals(True)
                box.setValue(getattr(self.cfg, name))
                box.blockSignals(False)
            self.config_changed.emit()
