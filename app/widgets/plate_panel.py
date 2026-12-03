# -*- coding: utf-8 -*-
"""plate_panel：校正后车牌 + 字符切图序列（§5.1 中栏，可点击放大 TODO）。"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget


def _to_pixmap(bgr_or_gray, h: int = 90) -> QPixmap:
    if bgr_or_gray is None:
        return QPixmap()
    if bgr_or_gray.ndim == 2:
        rgb = cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2RGB)
    ch, cw = rgb.shape[:2]
    qimg = QImage(rgb.data, cw, ch, 3 * cw, QImage.Format_RGB888)
    pm = QPixmap.fromImage(qimg)
    return pm.scaledToHeight(h)


class PlatePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._plate = QLabel("校正后车牌")
        self._plate.setMinimumHeight(100)
        self._plate.setStyleSheet("border: 1px solid #888; background: #222;")
        self._chars_layout = QGridLayout()
        lay = QVBoxLayout(self)
        lay.addWidget(self._plate)
        lay.addLayout(self._chars_layout)
        lay.addStretch(1)

    def show_plate(self, plate_img: np.ndarray | None):
        if plate_img is None:
            self._plate.setText("校正后车牌（未定位 / 未实现）")
        else:
            self._plate.setPixmap(_to_pixmap(plate_img, 90))

    def show_chars(self, chars: list):
        """chars: list[CharPred]，网格展示字符图 + 类别。"""
        while self._chars_layout.count():
            item = self._chars_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for i, ch in enumerate(chars or []):
            img_label = QLabel()
            img_label.setPixmap(_to_pixmap(ch.image, 64))
            text_label = QLabel(f"{ch.text}\n{ch.confidence:.2f}")
            text_label.setAlignment(5)  # AlignCenter
            self._chars_layout.addWidget(img_label, 0, i)
            self._chars_layout.addWidget(text_label, 1, i)
