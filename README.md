# B02 复杂场景下的车牌定位与字符识别系统

《数字图像处理及应用》期末综合课程设计 · B 类（综合设计型）

**设计文档（唯一依据）**：本仓库 `docs/设计文档.md`（v1.5）。开发任何模块前先读对应章节；文档改动同步 §12 变更记录。
**第 3 周分派**：`docs/分工任务书.md`（每包 = 模块 + 移植指南 + 接口契约 + 验收线 + 红线；移植范本 `core/locator.py`）。

## 快速开始

**Python 版本：3.11 或 3.12**（勿用 3.13/3.14，部分依赖无预编译轮子）。

```bash
# 1. 在"含 main.py 的这一层目录"里建虚拟环境（Windows 用 .venv\Scripts\）
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install ...

# 2. 跑起来
.venv/bin/python main.py                        # GUI（Windows: .venv\Scripts\python ...）
.venv/bin/python tools/smoke_test.py            # 异常输入自测（四类，全过输出 PASS）
```

**PyCharm**：以本目录（含 `main.py`）为项目根打开；`Settings → Project → Python Interpreter → Add Local Interpreter → Existing`，指向 `.venv/bin/python`（Windows 为 `.venv\Scripts\python.exe`）。代码用 `from config import ...` 顶层绝对导入，打开上级目录会全盘 `ImportError`。

**数据获取**：`models/`（训练好的识别器权重）与 `results/`（评测结果）已随仓库走，克隆即可用；`data/`（673MB，5 万余张图）不入库，统一从 **GitHub Release 附件**下载：

```bash
# 浏览器下载 https://github.com/2jack5/-/releases 展开 Assets 里的 data.zip，或：
curl -L -o data.zip https://github.com/2jack5/-/releases/download/v1.0/data.zip
unzip data.zip    # 解出 data/ 到项目根目录（与 main.py 平级）
```

数据来源与目录结构明细见 `docs/数据说明.md`。

### Windows 从零完整流程（新机器照抄即可）

```bat
:: 0. 装 Python 3.12（官网 python.org，安装时勾选 Add to PATH；勿用 3.13/3.14）
::    Python 官方安装包自带 curl 与 tar，无需额外安装

:: 1. 克隆（拿到代码 + models/ 权重 + results/ 评测结果）
git clone https://github.com/2jack5/-.git
cd -

:: 2. 下载数据集（Release 附件 533MB，解出 data/ 到项目根，与 main.py 平级）
curl -L -o data.zip https://github.com/2jack5/-/releases/download/v1.0/data.zip
tar -xf data.zip

:: 3. 建虚拟环境并装依赖（在含 main.py 的这一层执行）
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

:: 4. 验证：异常输入自测（四类，全过输出 PASS）
.venv\Scripts\python tools\smoke_test.py

:: 5. 启动 GUI
.venv\Scripts\python main.py
```

**PyCharm 接线**（第 3 步之后）：`File → Open` 打开含 `main.py` 的目录为项目根（**不要打开上级目录**，否则 `from config import ...` 全盘 `ImportError`）；`Settings → Project → Python Interpreter → Add Local Interpreter → Existing`，选 `.venv\Scripts\python.exe`。解释器指向失效（报 `ModuleNotFoundError`）多半是残留了旧项目的 venv 路径，重新指一次即可。

## 目录 ↔ 设计文档对照

| 目录/文件 | 设计文档章节 | 负责人 | 状态 |
|---|---|---|---|
| `config.py` | §3 / §5.2 参数 + 65 类类别清单 + status 8 值枚举 | 共用 | ✅ 已实现 |
| `core/preprocess.py` | §4.1（CLAHE 只作用 L 通道，坐标换算） | A | ✅ 已实现 |
| `core/locator.py` | §4.2 双通道 + 评分器（不写死 3:1） | A | ✅ 初版（2026-12-03 移植+实现，权重调参在 val） |
| `core/rectify.py` | §4.3（minAreaRect 角度歧义避坑 §9.1） | B | ✅ 初版（2026-12-03 移植，quad_hint 接口） |
| `core/segmenter.py` | §4.4（剔"·"、seg_count_abnormal、等比归一化） | B | ✅ 初版（三掩码择优 + 槽位兜底，分割留存 71.8%） |
| `core/recognizer.py` | §4.5 双分支（省份 CNN 64×64 + HOG-SVM 48×48） | C | ✅ 初版（2026-12-03 双分支 HOG-SVM 已接入；省份 CNN 待升级） |
| `core/features.py` | §4.5 字符特征（训练/推理统一自实现 HOG） | C | ✅ 已实现 |
| `core/baseline_hyperlpr.py` | §6.3 基线（识别级 / 端到端双口径） | C | TODO |
| `core/pipeline.py` | §4.6 串接 + try/except + 坐标红线 | 共用 | ✅ 已实现 |
| `core/data_types.py` | §4.6 PlateResult（plate_quad 评测数据源） | 共用 | ✅ 已实现 |
| `app/` | §5 GUI 六项功能 / QThread+防抖竞态 §5.4 | D | ✅ 骨架可用 |
| `eval/run_benchmark.py` | §6.2/6.3 三项指标（多边形 IoU 口径） | C | ✅ 骨架可用 |
| `eval/make_degraded.py` | §6.2 合成退化条件矩阵 | A/C | ✅ 已实现 |
| `eval/plot_curves.py` | §6.3 五类图表 | C | TODO |
| `tools/make_char_dataset.py` | §4.5 训练数据（CCPD 裁剪 + 字体合成） | C | ✅ 初版（固定槽位切样 + 31 省字体合成） |
| `tools/train_classifier.py` | §4.5 训练 + 日志留存 | C | ✅ 初版（双分支 LinearSVC；CNN 升级待补） |
| `tools/smoke_test.py` | §9.2 四类异常输入自测 | 共用 | ✅ 已实现 |

## 开发约定（红线，违反 = 重写）

1. `pipeline.py` 只接收 `(图像, Config)`；GUI 不写算法；eval 无界面跑同一 pipeline（§3）。
2. 所有输出坐标一律原图坐标系（§4.6 坐标红线）。
3. 模块输入按 §4.6 接线表：颜色通道用光照补偿图、边缘通道用去噪灰度图。
4. status 8 值固定枚举（`config.Status`），非预期异常落 `unknown_error` 并附消息，绝不崩 GUI。
5. 类别 id 统一用 `config.CLASSES` 索引（65 类唯一来源）。
6. 训练/测试图像级隔离（§6.2），禁止按字符随机划分。

## 提交（§11）

01_源代码 / 02_运行配置与说明 / 03_测试数据 / 04_实验结果 / 05_模型与来源说明 / 06_报告电子版 / 07_成员分工与过程记录
