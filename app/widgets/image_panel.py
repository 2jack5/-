# -*- coding: utf-8 -*-
"""image_panel：原图 + 候选框/定位框叠加（§5.1 左栏）。

绿=最终定位，黄=备选候选；plate_quad 存在时画四边形（多边形 IoU 可视化同源）。
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

GREEN = (0, 200, 0)
YELLOW = (0, 210, 230)


class ImagePanel(QWidget):
    def __init__(self, title: str = "原图", parent=None):
        super().__init__(parent)
        self._label = QLabel(title)
        self._label.setMinimumSize(360, 280)
        self._label.setStyleSheet("border: 1px solid #888; background: #222;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._label)

    def show(self, bgr: np.ndarray | None, plate_box=None, quads=None, candidates=None):
        """bgr: 原图；plate_box: (x,y,w,h) 原图坐标；quads: [[x,y]×4]；candidates: [(score,box)]。"""
        if bgr is None:
            self._label.setText("未导入图像")
            return
        img = bgr.copy()
        h, w = img.shape[:2]
        for score, box in (candidates or [])[1:4]:  # 备选 Top-2~3
            x, y, bw, bh = [int(v) for v in box]
            cv2.rectangle(img, (x, y), (x + bw, y + bh), YELLOW, 2)
        for quad in (quads or []):
            pts = np.array(quad, dtype=np.int32)
            cv2.polylines(img, [pts], True, GREEN, 2)
        if plate_box is not None:
            x, y, bw, bh = [int(v) for v in plate_box]
            cv2.rectangle(img, (x, y), (x + bw, y + bh), GREEN, 2)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self._label.size(), 1, 1))  # KeepAspectRatio=1, FastTransformation=1
