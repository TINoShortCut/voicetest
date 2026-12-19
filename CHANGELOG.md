# Changelog

本文件记录每个版本的改动，格式遵循 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

分类含义：**Added** 新增功能 · **Changed** 对现有功能的改动 · **Fixed** 修复的问题。

## [1.1.0] - 2026-12-19

对接真实 TAUKADIAL 数据（中英混合），新增独立测试评估、长音频支持、自动语言检测、断点续训与批量预测。老命令保持兼容。

### Added
- 新增 `src/data_adapter.py` 数据适配层：自动翻译原始列名（`tkdname/age/sex/mmse/dx`），`dx` 转 0/1 标签，从 `taukdial-162-3` 拆出人员编号，自动拼音频路径。
- 新增 `scripts/06_test_evaluate.py`：对独立测试集做一次推理，阈值固定用验证集结果，答案表只在对分时读取，无答案表则只导出预测。
- `src/predict.py` 新增 `collect_dataset_predictions`（纯前向收集）和 `predict_many`（大模型只加载一次、批量预测）。
- `config.yaml` 新增 `auto_detect_language`、`default_language`、`audio_suffix` 及三张表路径（`train_metadata_path`、`test_metadata_path`、`test_truth_path`）。
- `scripts/02_extract_features.py` 新增 `--source all/train/test`；`scripts/03_train.py` 新增 `--resume`；`scripts/05_predict.py` 新增 `--language auto`。
- 新增 `data/train_metadata.csv`、`data/test_metadata.csv`、`data/test_truth.csv` 三个仅表头模板。

### Changed
- `src/audio_features.py`：用 30 秒滑动窗口替代 `pad_or_trim`，逐块编码后沿时间拼接并切除末窗口补零帧，长录音不再被截断；函数签名与返回形状不变。
- `src/build_cache.py`：读表改走适配层，`process_all_recordings` 支持 `metadata_path` 指定表，处理前检查 wav 是否存在，缺失则跳过并在结尾汇总。
- `src/train.py`：每轮保存 `resume_<task>.pt`（含模型、优化器、轮数、最佳损失、耐心值、历史），`resume=True` 可恢复续训，正常结束自动删除断点。
- `src/config.py`：把新增配置键统一解析为绝对路径。
- `src/predict.py`：`predict_audio` 增加 `whisper_model`、`text_encoder` 可选参数以复用已加载模型。

### Fixed
- 修复新版 Whisper（20250625 起）常量路径变更导致的 `AttributeError`：`whisper.N_SAMPLES` 改为 `whisper.audio.N_SAMPLES`，并显式 `import whisper.audio`。
- 修复文件名重复后缀导致的 `.wav.wav` 问题（适配层自动剥离已有后缀）。
- 修复语言写死导致英文录音被按中文转写的问题：默认自动检测，按每段实际语言转写。
- 修复单个 wav 缺失导致整批特征提取中断的问题：改为跳过并汇总缺失清单。

## [1.0.0]

初始迷你测试版。

- 用假数据/少量录音跑通单条流水线，单一 `metadata.csv`。
- 声音特征经 `pad_or_trim` 只处理前 30 秒，语言写死。
- 仅对模型内部保存的验证记录打分，无独立测试集入口。
