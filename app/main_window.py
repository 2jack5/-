# -*- coding: utf-8 -*-
"""主窗口（§5）：布局 / 六项通用功能 / QThread + 防抖竞态（§5.4）。

- pipeline 在 QThread worker 中执行，GUI 主线程只接收结果信号；
- 调参后 ~300ms 防抖重跑；
- 防抖竞态：generation 计数器——旧 worker 结果到达时若代数不符则丢弃，
  避免旧结果覆盖新调参结果（稳定性 4 分关键细节，§5.4）；
- 识别记录写 records/records.csv，含当次 Config 快照 JSON（§5.2）。
"""
from __future__ import annotations

import copy
import csv
import json
import os
import time

import cv2
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton,
                               QStatusBar, QVBoxLayout, QWidget)

from config import PlateConfig, Status
from core.data_types import PlateResult
from core.pipeline import load_image, run_pipeline
from app.widgets.image_panel import ImagePanel
from app.widgets.plate_panel import PlatePanel
from app.widgets.result_panel import ResultPanel
from app.widgets.param_panel import ParamPanel


class PipelineWorker(QThread):
    finished_with_result = Signal(int, object)  # (generation, PlateResult)

    def __init__(self, generation: int, img, cfg, stage: str, parent=None):
        super().__init__(parent)
        self._gen = generation
        self._img = img
        self._cfg = cfg
        self._stage = stage

    def run(self):
        result = run_pipeline(self._img, self._cfg, stage=self._stage)
        self.finished_with_result.emit(self._gen, result)


STAGES = [("full", "运行全流程"), ("locate", "① 定位"), ("rectify", "② 校正"),
          ("segment", "③ 分割"), ("recognize", "④ 识别")]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("B02 复杂场景下的车牌定位与字符识别系统")
        self.resize(1200, 760)

        self.cfg = PlateConfig()
        self.img = None            # 原图（BGR）
        self.result: PlateResult | None = None
        self._generation = 0       # 防抖竞态计数器
        self._worker: PipelineWorker | None = None
        self._last_image_path = ""

        # ---- 工具栏 ----
        tb = QHBoxLayout()
        btn_open = QPushButton("导入图像")
        btn_open.clicked.connect(self.on_open)
        self._stage_buttons = QButtonGroup(self)
        for stage, label in STAGES:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, s=stage: self.on_run(s))
            self._stage_buttons.addButton(b)
            tb.addWidget(b)
        tb.addWidget(btn_open)
        tb.addStretch(1)

        # ---- 三栏 ----
        self.image_panel = ImagePanel("原图（绿=定位，黄=备选）")
        self.plate_panel = PlatePanel()
        self.result_panel = ResultPanel()
        self.result_panel.save_requested.connect(self.on_save_record)
        mid = QHBoxLayout()
        mid.addWidget(self.image_panel, 4)
        mid.addWidget(self.plate_panel, 3)
        mid.addWidget(self.result_panel, 3)

        self.param_panel = ParamPanel(self.cfg)
        self.param_panel.config_changed.connect(self._on_params_changed)

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(tb)
        lay.addLayout(mid, 1)
        lay.addWidget(QLabel("参数区（≥2 个有算法意义的参数，改动后自动重跑）"))
        lay.addWidget(self.param_panel)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪 — 导入图像后点击「运行全流程」")

        # ---- 防抖定时器 ----
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(300)
        self._debounce.timeout.connect(lambda: self.on_run("full"))

    # ---------------- 数据输入 ----------------
    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入图像", "", "图像 (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        try:
            self.img = load_image(path)
        except Exception as e:
            QMessageBox.warning(self, "输入无效", f"非法文件: {e}")  # 输入有效性检查（§5.2）
            return
        self._last_image_path = path
        self.result = None
        self.image_panel.show(self.img)
        self.plate_panel.show_plate(None)
        self.result_panel.show_result([], None, "ready")
        self.statusBar().showMessage(f"已载入: {os.path.basename(path)}")
        self.on_run("full")

    # ---------------- 核心算法执行（QThread + generation 竞态） ----------------
    def on_run(self, stage: str):
        if self.img is None:
            self.statusBar().showMessage("请先导入图像")
            return
        self._generation += 1
        self._worker = PipelineWorker(self._generation, self.img, copy.copy(self.cfg), stage, self)
        self._worker.finished_with_result.connect(self._on_result)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()
        self.statusBar().showMessage("运行中…")

    def _on_result(self, generation: int, result: PlateResult):
        if generation != self._generation:   # 旧结果：丢弃（§5.4 竞态处理）
            return
        self.result = result
        ok = result.status == Status.OK
        self.image_panel.show(
            self.img,
            plate_box=result.plate_box if result.plate_box else None,
            quads=[result.plate_quad] if result.plate_quad else None,
            candidates=result.candidates,
        )
        self.plate_panel.show_plate(result.stage_thumbs.get("plate"))
        self.plate_panel.show_chars(result.chars)
        self.result_panel.show_result(result.chars, result.text, result.status, result.message)

        # 异常提示（§5.3：不白屏不崩溃）
        if result.status == Status.NO_CANDIDATE:
            QMessageBox.information(self, "未检测到候选区域", result.message or "未检测到候选区域，可尝试调整参数")
        elif result.status == Status.SEG_COUNT_ABNORMAL:
            QMessageBox.warning(self, "分割异常", result.message)
        elif result.status in (Status.UNKNOWN_ERROR, Status.RECT_FAILED, Status.SEG_FAILED, Status.INVALID_FILE):
            QMessageBox.critical(self, "发生内部错误", result.message or result.status)
        self.statusBar().showMessage(f"status={result.status}  {result.message}")

    # ---------------- 参数交互（300ms 防抖） ----------------
    def _on_params_changed(self):
        self._debounce.start()

    # ---------------- 结果保存（含 Config 快照，§5.2） ----------------
    def on_save_record(self, text: str, status_line: str, manual_corrected: bool):
        if self.result is None:
            return
        os.makedirs("records", exist_ok=True)
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "image": self._last_image_path,
            "status": self.result.status,
            "message": self.result.message,
            "recognized": self.result.text or "",
            "corrected": text,
            "manual_corrected": int(manual_corrected),
            "rect_angle": self.result.rect_angle,
            "plate_box": json.dumps(self.result.plate_box) if self.result.plate_box else "",
            "plate_quad": json.dumps(self.result.plate_quad) if self.result.plate_quad else "",
            "char_confidences": json.dumps([c.confidence for c in self.result.chars]),
            "config_snapshot": json.loads(self.cfg.to_json()),
        }
        csv_path = os.path.join("records", "records.csv")
        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        self.statusBar().showMessage(f"记录已写入 {csv_path}"
                                     + ("（人工修正已标记）" if manual_corrected else ""))
