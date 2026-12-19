# 语音多模态 MCI 评估项目（v1.1）

本项目是论文《Integrating Speech, Text, and Pauses for Bilingual MCI Assessment》（Paper 5）的**迷你复现版**。它用一段人自发说话的录音，完成两类任务：

- **分类（classification）**：判断这个人是「正常（NC）」还是「轻度认知障碍（MCI）」，输出 0/1；
- **回归（regression）**：预测这个人的 MMSE 认知评分（0~30 的数字）。

数据来自 Interspeech 2024 TAUKADIAL 挑战，是**中英双语混合**数据（公开训练集 129 人 / 387 段，另有隐藏测试集 40 人 / 120 段）。

---

## 一、核心逻辑（数据怎么一路流动）

```
原始录音 wav
   │
   ├─ Whisper 转写（自动检测中/英）→ 文字 + 每个词的时间戳
   │
   ├─ 停顿特征：词与词之间的空白 → 3 个统计量 → log(1+x)
   ├─ 声音特征：Whisper encoder 输出 → 每段 1024 维
   └─ 文字特征：XLM-R 编码 → 每段 768 维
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
python -m venv voice261130
.\voice261130\Scripts\Activate.ps1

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

- 所有 wav 放进 `data/raw/audio/`，文件名形如 `taukdial-162-3.wav`；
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
python scripts/05_predict.py --task classification --audio data/raw/audio/taukdial-002-1.wav
```

---

## 四、目录结构

```
voice/
├── config.yaml              # 所有固定参数集中管理
├── requirements.txt         # 依赖清单
├── build_dataflow.py        # 辅助脚本
├── data/
│   ├── raw/audio/           # 原始 wav（训练、测试同一目录）
│   ├── transcripts/         # Whisper 转写 json（运行后生成）
│   ├── features/            # 特征 npz（运行后生成）
│   ├── train_metadata.csv   # 训练清单
│   ├── test_metadata.csv    # 测试清单（无标签）
│   └── test_truth.csv       # 测试真实答案（锁存）
├── src/                     # 核心模块，每个文件负责一道工序
├── scripts/                 # 命令行入口，按编号顺序运行
└── outputs/
    ├── models/              # best_*.pt 最佳模型、resume_*.pt 断点
    ├── logs/                # 训练历史 json
    └── figures/             # 损失曲线 png
```

---

## 五、src 模块分工

| 文件 | 负责的功能 |
|---|---|
| `config.py` | 读取 config.yaml，把路径键转成绝对路径 |
| `data_adapter.py` | **（v1.1 新增）** 原始 csv 列名翻译、dx 转 0/1、拆人编号、拼路径、自动检测语言 |
| `transcribe.py` | Whisper 模型加载、转写、json 存取 |
| `pauses.py` | 词间空白、停顿统计、log1p |
| `audio_features.py` | Whisper encoder 声音特征，长音频滑动窗口 |
| `text_features.py` | XLM-R 文字特征 |
| `features.py` | 共享的三路特征总装，保证训练与预测口径一致 |
| `build_cache.py` | 批量处理录音、保存 npz、缺失文件检查 |
| `dataset.py` | 特征读取、补齐掩码、按人不相交划分、归一化统计 |
| `model.py` | 注意力池化、停顿残差、多模态融合模型 |
| `losses.py` | 三头加权损失（0.6/0.2/0.2） |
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

2. **自动语言检测**：`config.yaml` 中 `auto_detect_language: true`，每段录音先判断中/英再转写，适配中英混合数据。

3. **长音频支持**：按 30 秒滑动窗口切块、逐块过 encoder、再沿时间拼接，超过 30 秒的录音不再被截断。

4. **断点续训**：每轮刷新 `resume_<task>.pt`，手动中断后 `--resume` 即可恢复，正常结束自动删除断点。

---

## 八、当前性能现状（实话）

在隐藏测试集上的一次实测：

| 任务 | 指标 | 结果 |
|---|---|---|
| 分类 | UAR / Accuracy / F1 | 0.553 / 0.575 / 0.712 |
| 回归 | RMSE / R² | 2.834 / 0.064 |

- 分类接近随机线，与该挑战隐藏测试集上「专业队伍也常为 chance-level」的公开记录吻合；
- 回归 RMSE 2.834 落在专业参赛队伍公开成绩（约 2.77~2.91）区间内；
- 主要瓶颈是样本量小、模型容量相对数据偏大导致的过拟合。流程正确性（不泄露、按人划分、自动检测）均已验证。
