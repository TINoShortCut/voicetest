# Voice Multimodal MCI Assessment (v1.1)

This project takes a recording of spontaneous speech and runs two tasks on it:

- **Classification**: decide whether the speaker is healthy (NC) or has mild cognitive impairment (MCI), output 0/1;
- **Regression**: predict the speaker's MMSE score (a number from 0 to 30).

The data comes from the Interspeech 2024 TAUKADIAL challenge and is a **bilingual Chinese/English** mix, split into a public training set and a hidden test set.

---

## 1. How It Works (data flow)

```
raw wav recording
   │
   ├─ Whisper transcription (auto-detect Chinese/English) → text + word timestamps
   │
   ├─ Pause features: gaps between words → a few statistics → log(1+x)
   ├─ Audio features: Whisper encoder output → fixed-size vector per segment
   └─ Text features: XLM-R encoding → fixed-size vector per segment
   │
   ▼
multimodal model (attention pooling + pause residual fusion)
   │
   ├─ Classification: logit → threshold → 0/1
   └─ Regression: predicted MMSE score directly
```

Think of audio, text, and pauses as three streams flowing into one lake (the fusion model), which then produces a single answer.

---

## 2. Setup

A dedicated Python 3.11 virtual environment is recommended, and ffmpeg must be installed on the system.

```powershell
# Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install a CUDA-enabled PyTorch (pick the right build from the official site), then the rest
pip install -r requirements.txt
```

Environment check:

```powershell
python scripts/00_check_env.py
```

---

## 3. Full Pipeline

**1. Prepare the data**

- Put all wav files in `data/raw/audio/` (any consistent file naming works);
- Fill the training list in `data/train_metadata.csv` and the test list in `data/test_metadata.csv`;
- Keep the test ground truth `data/test_truth.csv` locked away; use it only at final scoring.

**2. Extract features (long audio, auto language detection)**

```powershell
python scripts/02_extract_features.py                 # everything by default
python scripts/02_extract_features.py --source train  # training set only
python scripts/02_extract_features.py --source test   # test set only
```

Transcript json files go to `data/transcripts/`, feature npz files go to `data/features/`.

**3. Train (classification and regression separately)**

```powershell
python scripts/03_train.py --task classification
python scripts/03_train.py --task regression
```

Resume after an interruption:

```powershell
python scripts/03_train.py --task classification --resume
```

**4. Independent test-set evaluation**

```powershell
python scripts/06_test_evaluate.py --task classification
python scripts/06_test_evaluate.py --task regression
```

**5. Predict a single new recording**

```powershell
python scripts/05_predict.py --task classification --audio data/raw/audio/recording_001.wav
```

---

## 4. Directory Layout

```
voice/
├── config.yaml              # all fixed parameters in one place
├── requirements.txt         # dependencies
├── build_dataflow.py        # helper script
├── data/                    # local data only, never committed
│   ├── raw/audio/           # raw wav files (train and test share one folder)
│   ├── transcripts/         # Whisper transcript json (generated)
│   ├── features/            # feature npz (generated)
│   ├── train_metadata.csv   # training list
│   ├── test_metadata.csv    # test list (no labels)
│   └── test_truth.csv       # test ground truth (locked)
├── src/                     # core modules, one file per step
├── scripts/                 # command-line entry points, run in numbered order
└── outputs/                 # local outputs only, never committed
    ├── models/              # best models and resume checkpoints
    ├── logs/                # training history json
    └── figures/             # loss curve png
```

---

## 5. The `src` Modules

| File | Responsibility |
|---|---|
| `config.py` | Load config.yaml and turn path keys into absolute paths |
| `data_adapter.py` | **(new in v1.1)** Raw csv column mapping, label encoding, participant id extraction, path building, auto language |
| `transcribe.py` | Whisper loading, transcription, json read/write |
| `pauses.py` | Inter-word gaps, pause statistics, log1p |
| `audio_features.py` | Whisper encoder audio features, long-audio sliding windows |
| `text_features.py` | XLM-R text features |
| `features.py` | Shared assembly of the three feature paths, keeping train and predict consistent |
| `build_cache.py` | Batch processing, npz saving, missing-file checks |
| `dataset.py` | Feature loading, padding masks, participant-level splits, normalization stats |
| `model.py` | Attention pooling, pause residual, multimodal fusion model |
| `losses.py` | Multi-head weighted loss |
| `train.py` | Training loop, early stopping, checkpoint resume, best-model saving |
| `evaluate.py` | Per-participant voting/averaging, threshold selection, metrics |
| `predict.py` | End-to-end prediction, batch prediction, forward-only collection |

---

## 6. The `scripts` Entry Points

| Script | Function |
|---|---|
| `00_check_env.py` | Environment check |
| `01_transcribe.py` | Standalone transcription |
| `02_extract_features.py` | Extract and cache the three feature paths, supports `--source` |
| `03_train.py` | Training, supports `--resume` |
| `04_evaluate.py` | Internal validation evaluation |
| `05_predict.py` | Single-recording prediction, supports `--language auto` |
| `06_test_evaluate.py` | **(new in v1.1)** Independent test-set evaluation |

---

## 7. Key Design Points

1. **Preventing data leakage**
   - Splits are disjoint by participant: all recordings of one person go to the same set;
   - Normalization mean/std are computed on the training set only and stored in the model as buffers;
   - The classification threshold is chosen on the validation set and fixed before testing;
   - The test ground truth is read only once, at scoring.

2. **Automatic language detection**: with `auto_detect_language` enabled in config.yaml, each recording is identified as Chinese or English before transcription, fitting the bilingual data.

3. **Long-audio support**: recordings are cut into fixed-length sliding windows, encoded block by block, and stitched back along time, so long audio is no longer truncated.

4. **Checkpoint resume**: a checkpoint is refreshed every epoch; after a manual stop, `--resume` restores the run, and the checkpoint is deleted on normal completion.

---

## 8. Current Performance (honest assessment)

One run on the hidden test set:

| Task | Metric | Result |
|---|---|---|
| Classification | UAR / Accuracy / F1 | 0.553 / 0.575 / 0.712 |
| Regression | RMSE / R² | 2.834 / 0.064 |

- Classification is near the chance line, consistent with public records that even strong teams often score at chance level on this hidden set;
- The regression RMSE of 2.834 sits within the range publicly reported by participating teams;
- The main bottleneck is the small sample size and overfitting from a model that is relatively large for the data. The pipeline itself (no leakage, participant-level splits, auto detection) has been verified.

---

## 9. Privacy and Data Handling

- **No participant data is committed.** The repository contains source code and documentation only — no real audio, transcripts, labels, or any personally identifiable information. The `data/` directory, audio files, and model weights are excluded by `.gitignore`.
- **Participant-level splits** keep every recording of a person inside a single set, and the ground-truth table stays local and is never uploaded.
- **The numbers in the architecture are model settings, not personal data.** Any vector sizes mentioned in the code come from the fixed dimensions of public pretrained models and the fusion network; they describe the model structure and cannot identify any individual.
- To run the project, a user supplies their own data locally; nothing about that data leaves the machine through this repository.

---
---

# 语音多模态 MCI 评估项目（v1.1）

本项目用一段人自发说话的录音，完成两类任务：

- **分类（classification）**：判断这个人是「正常（NC）」还是「轻度认知障碍（MCI）」，输出 0/1；
- **回归（regression）**：预测这个人的 MMSE 认知评分（0~30 的数字）。

数据来自 Interspeech 2024 TAUKADIAL 挑战，是**中英双语混合**数据，分为公开训练集和隐藏测试集。

---

## 一、核心逻辑（数据怎么一路流动）

```
原始录音 wav
   │
   ├─ Whisper 转写（自动检测中/英）→ 文字 + 每个词的时间戳
   │
   ├─ 停顿特征：词与词之间的空白 → 少量统计量 → log(1+x)
   ├─ 声音特征：Whisper encoder 输出 → 每段固定长度向量
   └─ 文字特征：XLM-R 编码 → 每段固定长度向量
   │
   ▼
多模态模型（注意力池化 + 停顿残差融合）
   │
   ├─ 分类：输出 logit → 阈值判断 0/1
   └─ 回归：直接输出预测 MMSE 分数
```

打个比方：声音、文字、停顿像三条小河，最后汇进同一个湖（融合模型），再由湖给出一个结论。

---

## 二、环境搭建

建议使用 Python 3.11 的独立虚拟环境，并确保系统已安装 ffmpeg。

```powershell
# 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装支持 CUDA 的 PyTorch（按官网选择对应版本），再安装其余依赖
pip install -r requirements.txt
```

环境自检：

```powershell
python scripts/00_check_env.py
```

---

## 三、完整运行流程

**1. 准备数据**

- 所有 wav 放进 `data/raw/audio/`（用统一的命名方式即可）；
- 训练清单填 `data/train_metadata.csv`，测试清单填 `data/test_metadata.csv`；
- 测试真实答案 `data/test_truth.csv` 平时锁存，只在最后对答案时使用。

**2. 提取特征（长音频、自动检测语言）**

```powershell
python scripts/02_extract_features.py                 # 默认全部
python scripts/02_extract_features.py --source train  # 仅训练集
python scripts/02_extract_features.py --source test   # 仅测试集
```

转写 json 存到 `data/transcripts/`，特征 npz 存到 `data/features/`。

**3. 训练（分类与回归分开）**

```powershell
python scripts/03_train.py --task classification
python scripts/03_train.py --task regression
```

中断后接着跑：

```powershell
python scripts/03_train.py --task classification --resume
```

**4. 独立测试集评估**

```powershell
python scripts/06_test_evaluate.py --task classification
python scripts/06_test_evaluate.py --task regression
```

**5. 对单段新录音做预测**

```powershell
python scripts/05_predict.py --task classification --audio data/raw/audio/recording_001.wav
```

---

## 四、目录结构

```
voice/
├── config.yaml              # 所有固定参数集中管理
├── requirements.txt         # 依赖清单
├── build_dataflow.py        # 辅助脚本
├── data/                    # 仅本地数据，不提交
│   ├── raw/audio/           # 原始 wav（训练、测试同一目录）
│   ├── transcripts/         # Whisper 转写 json（运行后生成）
│   ├── features/            # 特征 npz（运行后生成）
│   ├── train_metadata.csv   # 训练清单
│   ├── test_metadata.csv    # 测试清单（无标签）
│   └── test_truth.csv       # 测试真实答案（锁存）
├── src/                     # 核心模块，每个文件负责一道工序
├── scripts/                 # 命令行入口，按编号顺序运行
└── outputs/                 # 仅本地产物，不提交
    ├── models/              # 最佳模型与断点
    ├── logs/                # 训练历史 json
    └── figures/             # 损失曲线 png
```

---

## 五、src 模块分工

| 文件 | 负责的功能 |
|---|---|
| `config.py` | 读取 config.yaml，把路径键转成绝对路径 |
| `data_adapter.py` | **（v1.1 新增）** 原始 csv 列名翻译、标签编码、拆人编号、拼路径、自动检测语言 |
| `transcribe.py` | Whisper 模型加载、转写、json 存取 |
| `pauses.py` | 词间空白、停顿统计、log1p |
| `audio_features.py` | Whisper encoder 声音特征，长音频滑动窗口 |
| `text_features.py` | XLM-R 文字特征 |
| `features.py` | 共享的三路特征总装，保证训练与预测口径一致 |
| `build_cache.py` | 批量处理录音、保存 npz、缺失文件检查 |
| `dataset.py` | 特征读取、补齐掩码、按人不相交划分、归一化统计 |
| `model.py` | 注意力池化、停顿残差、多模态融合模型 |
| `losses.py` | 多头加权损失 |
| `train.py` | 训练循环、早停、断点续训、保存最佳模型 |
| `evaluate.py` | 按人投票/平均、阈值选择、指标计算 |
| `predict.py` | 端到端预测、批量预测、纯前向收集 |

---

## 六、scripts 脚本分工

| 脚本 | 功能 |
|---|---|
| `00_check_env.py` | 环境自检 |
| `01_transcribe.py` | 单独转写 |
| `02_extract_features.py` | 提取并缓存三路特征，支持 `--source` |
| `03_train.py` | 训练，支持 `--resume` |
| `04_evaluate.py` | 内部验证评估 |
| `05_predict.py` | 单段录音预测，支持 `--language auto` |
| `06_test_evaluate.py` | **（v1.1 新增）** 独立测试集评估 |

---

## 七、关键设计

1. **防止数据泄露（抄答案）**
   - 按「人」不相交划分：同一人的所有录音整体去同一个集合；
   - 归一化 mean/std 只在训练集统计，作为 buffer 存进模型；
   - 分类阈值只在验证集选，固定后才用于测试；
   - 测试真实答案只在最后对一次。

2. **自动语言检测**：在 config.yaml 中开启 `auto_detect_language`，每段录音先判断中/英再转写，适配中英混合数据。

3. **长音频支持**：按固定长度滑动窗口切块、逐块过 encoder、再沿时间拼接，长录音不再被截断。

4. **断点续训**：每轮刷新断点文件，手动中断后 `--resume` 即可恢复，正常结束自动删除断点。

---

## 八、当前性能现状（实话）

在隐藏测试集上的一次实测：

| 任务 | 指标 | 结果 |
|---|---|---|
| 分类 | UAR / Accuracy / F1 | 0.553 / 0.575 / 0.712 |
| 回归 | RMSE / R² | 2.834 / 0.064 |

- 分类接近随机线，与该挑战隐藏测试集上「专业队伍也常为 chance-level」的公开记录吻合；
- 回归 RMSE 2.834 落在专业参赛队伍公开成绩的区间内；
- 主要瓶颈是样本量小、模型容量相对数据偏大导致的过拟合。流程正确性（不泄露、按人划分、自动检测）均已验证。

---

## 九、隐私与数据安全

- **不提交任何参与者数据。** 仓库里只有源代码和文档，没有真实音频、转写、标签或任何可识别个人身份的信息。`data/` 目录、音频文件和模型权重都由 `.gitignore` 排除。
- **按人划分**保证一个人的所有录音只待在同一个集合里，真实答案表只留在本地、绝不上传。
- **架构里的数字是模型设置，不是个人数据。** 代码中出现的向量长度来自公开预训练模型和融合网络的固定维度，描述的是模型结构，无法据此识别任何个人。
- 运行项目时，使用者在本地自行准备数据；通过这个仓库，数据不会离开本机。
