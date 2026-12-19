"""训练循环：模型怎么一轮一轮学，以及提前停止、保存最佳模型。
Training loop: how the model learns epoch by epoch, plus early stopping and
saving the best model.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data_adapter import load_standard_table
from src.dataset import (
    RecordingDataset,
    collate_fn,
    compute_feature_stats,
    split_by_participant,
)
from src.losses import multi_head_loss
from src.model import MultiModalModel


def get_targets(batch, task):
    """根据任务取对应的标签：分类取 diagnosis，回归取 mmse。
    Pick the right labels for the task: diagnosis for classification,
    mmse for regression.
    """
    return batch["diagnosis"] if task == "classification" else batch["mmse"]


def train_one_epoch(model, loader, optimizer, task, device, clip_value):
    """完整训练一轮：前向 -> 算损失 -> 反向 -> 裁剪梯度 -> 更新参数。
    One full training epoch: forward pass -> compute loss -> backprop ->
    clip gradients -> update parameters.
    """
    # 语法/Grammar: model.train() 切训练模式（启用 dropout）；total_loss 累加本轮损失。
    # model.train enables training mode and dropout; total_loss accumulates the epoch loss.
    model.train()
    total_loss = 0.0
    for batch in loader:
        # 语法/Grammar: .to(device) 把张量搬上显卡；模型调用等价于 forward。
        # to moves tensors to the device; calling the model runs forward.
        targets = get_targets(batch, task).to(device)
        preds = model(
            batch["audio"].to(device),
            batch["text"].to(device),
            batch["pause"].to(device),
            batch["mask"].to(device),
        )
        loss, _ = multi_head_loss(preds, targets, task, use_aux_heads=model.use_aux_heads)

        # 语法/Grammar（PyTorch 训练四步 / four training steps）:
        optimizer.zero_grad()   # ① 清空上一批梯度（梯度默认累加，不清理会算错）/ zero old gradients
        loss.backward()         # ② 反向传播，自动算每个权重的梯度 / backprop computes gradients
        # 语法/Grammar: clip_grad_norm_ 把整体梯度限制在 clip_value 内，防止梯度爆炸。
        # clip_grad_norm caps gradients to prevent blow-ups.
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        optimizer.step()        # ③ 优化器按梯度更新权重 / the optimizer updates weights
        # 语法/Grammar: loss.item() 把单元素张量转成普通 Python 数字。
        # item converts a one-element tensor to a plain number.
        total_loss += loss.item()
    # 语法/Grammar: len(loader) 是批次数；总和除以批次得平均损失。
    # len(loader) is the number of batches; divide to get the mean loss.
    return total_loss / len(loader)


@torch.no_grad()  # 语法/Grammar: 装饰器，给整个函数加"不记录梯度"规则，验证省显存。
# A decorator that disables gradient tracking for the whole function.
def validate(model, loader, task, device):
    """在验证集上考一次，返回平均损失和逐条预测（评估投票要用）。
    Run once on the validation set; return the mean loss and per-recording
    predictions (needed for voting during evaluation).
    """
    # 语法/Grammar: model.eval() 切评估模式，关掉 dropout，输出更稳定。
    # eval switches to inference mode and turns off dropout.
    model.eval()
    total_loss = 0.0
    records = []
    for batch in loader:
        targets = get_targets(batch, task).to(device)
        preds = model(
            batch["audio"].to(device),
            batch["text"].to(device),
            batch["pause"].to(device),
            batch["mask"].to(device),
        )
        loss, _ = multi_head_loss(preds, targets, task, use_aux_heads=model.use_aux_heads)
        total_loss += loss.item()

        # 预测时只看主头 fused / only the main fused head is used for prediction
        fused_output = preds["fused"].cpu()
        for i, participant_id in enumerate(batch["participant_ids"]):
            records.append(
                {
                    "participant_id": participant_id,
                    "recording_id": batch["recording_ids"][i],
                    "prediction": fused_output[i].item(),
                    "diagnosis": batch["diagnosis"][i].item(),
                    "mmse": batch["mmse"][i].item(),
                }
            )
    return total_loss / len(loader), records


def plot_curves(history, save_path):
    """画训练/验证损失曲线，方便肉眼判断有没有在学。
    Plot the training/validation loss curves so it is easy to see by eye
    whether the model is learning.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="train loss")
    plt.plot(history["val_loss"], label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def fit(cfg, task, resume=False):
    """管理整个训练过程：数据划分 -> 训练 -> 验证 -> 早停 -> 保存最佳模型。
    Manage the whole training process: data split -> train -> validate ->
    early stop -> save the best model.

    参数 / Parameters
    ----
    resume : 是否从断点接着跑。True 且存在断点文件时，恢复模型、优化器和轮数；
             没有断点文件则从头开始。
             Whether to resume from a checkpoint. When True and a checkpoint
             exists, the model, optimizer and epoch are restored; otherwise it
             starts from scratch.
    """
    # 语法/Grammar: torch.cuda.is_available() 返回布尔值，显卡不可用就退回 "cpu"。
    # is_available returns a bool; fall back to CPU if the GPU is missing.
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    # 优先用自带的训练表；没有配置就退回旧的单一表，保持向后兼容
    # Prefer the dedicated training table; fall back to the old single table
    # when it is not configured, for backward compatibility.
    train_table = cfg.get("train_metadata_path", cfg["metadata_path"])
    # 走适配层读取训练表，原始列名（tkdname/dx/mmse）会被自动翻译
    # Read the training table through the adapter; original columns
    # (tkdname/dx/mmse) are translated automatically.
    metadata = load_standard_table(train_table, cfg)
    print(f"训练只读取 / Training reads only: {train_table}（共 {len(metadata)} 条 / rows）")
    train_meta, val_meta = split_by_participant(metadata)

    # 语法/Grammar（DataLoader）:
    #   batch_size 一次端几份；shuffle=True 训练集打乱（学得更稳）；collate_fn 指定补齐函数。
    #   batch_size sets portions; shuffle reorders training data; collate_fn handles padding.
    train_loader = DataLoader(
        RecordingDataset(train_meta, cfg["feature_dir"]),
        batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        RecordingDataset(val_meta, cfg["feature_dir"]),
        batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn,
    )

    # 在训练集上统计三路 feature-wise z-score 的 mean/std
    # Compute feature-wise z-score mean/std of the three groups on the training set.
    stats = compute_feature_stats(train_meta, cfg["feature_dir"])
    # 语法/Grammar: .to(device) 把模型所有参数搬上显卡。
    # to moves every model parameter to the device.
    model = MultiModalModel(task, cfg, stats).to(device)
    lr = cfg["classification_lr"] if task == "classification" else cfg["regression_lr"]
    # 语法/Grammar: torch.optim.Adam 是优化器；model.parameters() 交出所有可调权重，lr=学习率（迈步大小）。
    # Adam is the optimizer; parameters hands over trainable weights; lr is the step size.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 两个模型文件：best 只存最佳版本；resume 是断点，每轮都刷新，用来“接着跑”
    # Two model files: best stores only the best version; resume is the checkpoint
    # refreshed every epoch and used to continue.
    model_path = Path(cfg["model_dir"]) / f"best_{task}.pt"
    resume_path = Path(cfg["model_dir"]) / f"resume_{task}.pt"
    curve_path = Path(cfg["figure_dir"]) / f"loss_curve_{task}.png"
    log_path = Path(cfg["log_dir"]) / f"train_{task}.json"
    # 保存前确保输出目录都存在（连上级一起建、已存在不报错）。
    # Make sure the output directories exist before saving anything.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 默认从第 1 轮开始；要求续训且断点存在时，把模型、优化器、轮数全部恢复
    # By default start at epoch 1; when resuming and a checkpoint exists, restore
    # the model, optimizer and epoch all together.
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_left = cfg["early_stop_patience"]
    start_epoch = 1

    if resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = checkpoint["history"]
        best_val_loss = checkpoint["best_val_loss"]
        patience_left = checkpoint["patience_left"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"从断点恢复 / Resuming from checkpoint：已完成 {checkpoint['epoch']} 轮，下一轮从 epoch {start_epoch} 开始")
    elif resume:
        print(f"没找到断点文件 / No checkpoint found: {resume_path}，从头开始 / starting from scratch")

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, task, device, cfg["gradient_clip"]
        )
        val_loss, val_records = validate(model, val_loader, task, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"第 {epoch:02d} 轮 / epoch {epoch:02d} | 训练损失 train {train_loss:.4f} | 验证损失 val {val_loss:.4f}")

        # 只保存验证成绩最好的那一次，不是最后一轮
        # Save only the version with the best validation score, not the last epoch
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_left = cfg["early_stop_patience"]
            # 语法/Grammar: torch.save(字典, 路径) 存盘；model.state_dict() 是所有权重的字典。
            # torch.save writes a dict; state_dict holds all model weights.
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "task": task,
                    "config": cfg,
                    "stats": stats,
                    "val_records": val_records,
                },
                model_path,
            )
        else:
            patience_left -= 1

        # 每轮结束都刷新断点（含优化器状态和当前轮数），这样手动 Ctrl+C 后能从这一轮接着跑
        # Refresh the checkpoint every epoch (with optimizer state and current epoch)
        # so a manual Ctrl+C lets training continue from this epoch.
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "patience_left": patience_left,
                "history": history,
                "task": task,
                "config": cfg,
                "stats": stats,
                "val_records": val_records,
            },
            resume_path,
        )

        if patience_left <= 0:
            print(f"验证损失连续 {cfg['early_stop_patience']} 轮没进步，提前停止。 / Validation loss has not improved for {cfg['early_stop_patience']} epochs; stopping early.")
            break

    plot_curves(history, curve_path)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # 正常跑完（早停或跑满）后删掉断点，避免下次新训练误续；手动中断时不会走到这里
    # Delete the checkpoint after a normal finish so a later fresh run does not
    # resume by mistake; a manual interruption never reaches here.
    if resume_path.exists():
        resume_path.unlink()

    print(f"最佳模型已保存 / Best model saved: {model_path}")
    return model_path
