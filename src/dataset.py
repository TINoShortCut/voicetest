"""数据集读取：把 .npz 特征整理成模型能吃的格式，并负责在训练集上统计归一化量。
Dataset reading: organize the .npz features into a model-ready format, and
compute normalization statistics on the training set.

难点：每段录音的片段数不一样（比如 4 个或 7 个），
不能直接叠成一个张量，需要补空白并配一个“掩码”：
mask = 1 表示真实片段，mask = 0 表示补的空白，不参与计算。
The difficulty: each recording has a different number of segments (e.g. 4 or
7), so they cannot be stacked directly into one tensor. Blank space must be
padded together with a "mask": mask = 1 means a real segment, mask = 0 means
padded blank space that does not take part in computation.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class RecordingDataset(Dataset):
    """根据 metadata 读取对应的 .npz 特征文件。
    Read the corresponding .npz feature files according to the metadata.
    """

    def __init__(self, metadata, feature_dir):
        """
        参数 / Parameters
        ----
        metadata    : 该数据集对应的 metadata DataFrame
        metadata    : the metadata DataFrame corresponding to this dataset
        feature_dir : 存放 .npz 的目录
        feature_dir : the directory holding the .npz files
        """
        # 语法/Grammar（pandas）: .reset_index(drop=True) 把行号重新从 0 排，
        # drop=True 不保留旧行号；这样后面才能靠连续行号取数据。
        # reset_index renumbers rows from 0; drop discards the old index.
        self.metadata = metadata.reset_index(drop=True)
        self.feature_dir = Path(feature_dir)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        # 语法/Grammar（pandas）: .iloc[index] 按行号取一行（一个 Series 对象）。
        # .iloc reads one row by position (a pandas Series).
        row = self.metadata.iloc[index]
        # 语法/Grammar: np.load 读取 npz；allow_pickle=False 更安全（不反序列化对象）。
        # np.load reads an npz; allow_pickle=False is safer.
        data = np.load(
            self.feature_dir / f"{row['recording_id']}.npz",
            allow_pickle=False,
        )
        return {
            # 语法/Grammar（PyTorch）: torch.from_numpy 把 NumPy 数组转成张量（共享内存，不拷贝）。
            # torch.from_numpy converts a NumPy array to a tensor (shared memory).
            "audio": torch.from_numpy(data["audio_features"]),     # [N,1024]
            "text": torch.from_numpy(data["text_features"]),       # [N,768]
            "pause": torch.from_numpy(data["pause_features"]),     # [3]
            # 语法/Grammar: torch.tensor(值) 直接造一个新张量。
            # torch.tensor builds a new tensor from a value.
            "diagnosis": torch.tensor(float(data["diagnosis"])),   # 0/1
            "mmse": torch.tensor(float(data["mmse"])),             # 分数 / score
            "participant_id": str(data["participant_id"]),
            "recording_id": str(data["recording_id"]),
        }


def collate_fn(batch):
    """把一批片段数不同的录音补齐到同样长度，并生成掩码。
    Pad a batch of recordings with different segment counts to the same length
    and generate the mask.

    返回的每个张量第 0 维都是 batch_size。
    The 0th dimension of every returned tensor is batch_size.
    """
    # 语法/Grammar: .shape[0] 取第 0 维大小；max(...) 生成器找出这批最大片段数。
    # shape[0] reads the first dimension; max over a generator finds the largest count.
    max_n = max(item["audio"].shape[0] for item in batch)
    batch_size = len(batch)
    audio_dim = batch[0]["audio"].shape[1]
    text_dim = batch[0]["text"].shape[1]

    # 语法/Grammar: torch.zeros(形状) 造全 0 张量，先占好补齐用的位置。
    # torch.zeros builds all-zero tensors as placeholders for padding.
    audio_padded = torch.zeros(batch_size, max_n, audio_dim)
    text_padded = torch.zeros(batch_size, max_n, text_dim)
    mask = torch.zeros(batch_size, max_n)
    # 语法/Grammar: torch.stack 把同形状张量叠成一个带批次维的张量。
    # torch.stack joins equal-shape tensors into one batched tensor.
    pause = torch.stack([item["pause"] for item in batch])
    diagnosis = torch.stack([item["diagnosis"] for item in batch])
    mmse = torch.stack([item["mmse"] for item in batch])

    # 语法/Grammar: enumerate 同时给编号和元素。
    # enumerate provides both an index and the element.
    for i, item in enumerate(batch):
        n = item["audio"].shape[0]
        # 语法/Grammar: 张量[i, :n] 是"切片赋值"，把真实片段写进前 n 个位置。
        # Slice assignment writes real segments into the first n positions.
        audio_padded[i, :n] = item["audio"]
        text_padded[i, :n] = item["text"]
        mask[i, :n] = 1.0  # 前 n 个是真实片段 / the first n are real segments

    return {
        "audio": audio_padded,
        "text": text_padded,
        "pause": pause,
        "mask": mask,
        "diagnosis": diagnosis,
        "mmse": mmse,
        "participant_ids": [item["participant_id"] for item in batch],
        "recording_ids": [item["recording_id"] for item in batch],
    }


def split_by_participant(metadata, val_ratio=0.2, seed=42):
    """按“人”划分训练集和验证集。论文为说话人不相交的 80/20。
    Split by participant with disjoint speakers. The paper uses 80/20.

    同一个人的所有录音必须全部进同一边，
    不能让模型在训练时提前见过“考题里的人”。
    All recordings of the same participant must go entirely to the same side;
    the model must not have seen "the people in the exam" ahead of time.
    """
    # 语法/Grammar（pandas）: .unique() 取该列去重后的所有值。
    # .unique returns the distinct values of the column.
    participants = metadata["participant_id"].unique()
    # 语法/Grammar（NumPy）: np.random.default_rng(seed) 造随机数生成器，
    # 固定 seed 让每次结果可复现；.shuffle 原地打乱。
    # default_rng creates a reproducible generator; shuffle reorders in place.
    rng = np.random.default_rng(seed)
    rng.shuffle(participants)

    # 语法/Grammar: round 四舍五入，max(1,...) 保证至少 1 人。
    # round then max ensure at least one validation participant.
    val_count = max(1, int(round(len(participants) * val_ratio)))
    val_participants = set(participants[:val_count])

    # 语法/Grammar: .isin(集合) 逐行判断是否在名单里，得到一排布尔值；
    # 前缀 ~ 是"按位取反"，用来挑训练集。
    # isin tests membership per row; ~ negates booleans to select the training set.
    val_mask = metadata["participant_id"].isin(val_participants)
    train_metadata = metadata[~val_mask].reset_index(drop=True)
    val_metadata = metadata[val_mask].reset_index(drop=True)
    return train_metadata, val_metadata


def compute_feature_stats(train_metadata, feature_dir):
    """在训练集上统计三路特征每个维度的平均值和标准差（feature-wise z-score 用）。
    Compute per-dimension mean and standard deviation of the three feature
    groups on the training set (for feature-wise z-score).

    简化版：数据量小，直接把所有特征拼进内存，再逐维求 mean/std，
    比“流式累加”好懂得多。标准差用总体标准差（ddof=0），并夹到 1e-6 以上防止除 0。
    Simplified version: the data is small, so concatenate all features into
    memory and compute per-dimension mean/std directly (much easier to read than
    streaming). Standard deviation is population (ddof=0), clamped above 1e-6 to
    avoid division by zero.

    返回 dict，每个模态含形状对应的 mean/std（numpy，float32）。
    Returns a dict; each modality has mean/std numpy arrays (float32).
    """
    feature_dir = Path(feature_dir)

    # 收集三路特征：声音/文字按“片段”拼接，停顿按“录音”堆叠
    # Collect the three groups: audio/text are concatenated by segment, pause is stacked by recording.
    audios, texts, pauses = [], [], []
    for _, row in train_metadata.iterrows():
        data = np.load(
            feature_dir / f"{row['recording_id']}.npz", allow_pickle=False
        )
        audios.append(data["audio_features"])
        texts.append(data["text_features"])
        pauses.append(data["pause_features"])

    # 语法/Grammar（NumPy）:
    #   np.concatenate(列表, axis=0) 沿第 0 维拼成 [总片段数, dim]；
    #   np.stack(列表, axis=0) 把多个 [3] 叠成 [录音数, 3]。
    # concatenate joins along axis 0 into [total segments, dim]; stack turns [3]-vectors into [recordings, 3].
    audio_all = np.concatenate(audios, axis=0)
    text_all = np.concatenate(texts, axis=0)
    pause_all = np.stack(pauses, axis=0)

    def mean_std(x):
        # 语法/Grammar: .mean(axis=0) 沿行方向对每列求平均；.std(axis=0) 求每列标准差。
        # mean(axis=0) averages each column; std(axis=0) gives each column's spread.
        mean = x.mean(axis=0)
        # 语法/Grammar: np.maximum 逐元素取大，把标准差夹到不低于 1e-6，防止除以 0。
        # maximum clamps std to at least 1e-6 to avoid division by zero.
        std = np.maximum(x.std(axis=0), 1e-6)
        return mean.astype(np.float32), std.astype(np.float32)

    audio_mean, audio_std = mean_std(audio_all)
    text_mean, text_std = mean_std(text_all)
    pause_mean, pause_std = mean_std(pause_all)

    return {
        "audio_mean": audio_mean,
        "audio_std": audio_std,
        "text_mean": text_mean,
        "text_std": text_std,
        "pause_mean": pause_mean,
        "pause_std": pause_std,
    }
