# -*- coding: utf-8 -*-
"""result_panel：识别结果 + 人工核对接口（§5.1 右栏 / §5.3）。

- 整牌字符串可编辑 = 人工核对；
- [写入记录]：修正结果与修正前值、manual_corrected 标志一起写 records/；
- TODO：字符图点击弹出候选类别列表改判（§5.3）。
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QLineEdit, QListWidget, QPushButton,
                               QVBoxLayout, QWidget)


class ResultPanel(QWidget):
    save_requested = Signal(str, str, bool)  # (text, status, manual_corrected)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._origin_text = ""
        self._edit = QLineEdit()
        self._edit.setPlaceholderText("整牌字符串（可编辑=人工核对）")
        self._list = QListWidget()
        self._save_btn = QPushButton("写入记录")
        self._save_btn.clicked.connect(self._on_save)
        lay = QVBoxLayout(self)
        lay.addWidget(self._edit)
        lay.addWidget(self._list)
        lay.addWidget(self._save_btn)

    def show_result(self, chars: list, text: str | None, status: str, message: str = ""):
        self._origin_text = text or ""
        self._edit.setText(text or "")
        self._list.clear()
        self._list.addItem(f"status: {status}" + (f"  |  {message}" if message else ""))
        for ch in chars or []:
            self._list.addItem(f"{ch.text}  conf={ch.confidence:.3f}  seg={ch.seg_conf:.3f}")

    def _on_save(self):
        text = self._edit.text().strip()
        manual = text != self._origin_text
        self.save_requested.emit(text, self._list.item(0).text(), manual)
