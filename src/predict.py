"""预测新录音：加载训练好的模型，对一段没见过的录音给出结果。
Predict on a new recording: load the trained model and give a result for a
recording it has never seen.

流程和训练时完全一样：转写 -> 停顿 -> 声音特征 -> 文字特征 -> 模型。
The flow is exactly the same as during training: transcription -> pauses ->
audio features -> text features -> model.

归一化说明 / Normalization:
  feature-wise z-score 的 mean/std 已作为 buffer 存在模型里，加载模型即自动生效，
  保证预测与训练口径完全一致，不用再单独处理。
  The feature-wise z-score mean/std are stored as buffers inside the model and
  take effect automatically when the model is loaded, keeping prediction fully
  consistent with training.
"""
import torch

from src import text_features, transcribe
from src.features import extract_features_for_audio
from src.model import MultiModalModel


def load_trained_model(model_path, cfg):
    """从 .pt 文件恢复模型。
    Restore the model from a .pt file.
    """
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    # 语法/Grammar: torch.load 读回存盘；map_location 指定设备；weights_only=False 允许读非权重内容。
    # torch.load restores the checkpoint; map_location sets the device.
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    task = checkpoint["task"]
    # 归一化统计量在训练时已存进 checkpoint，直接用真实 stats 构造模型。
    # The normalization stats were saved into the checkpoint during training,
    # so build the model with the real stats directly.
    model = MultiModalModel(task, cfg, checkpoint["stats"]).to(device)
    # 语法/Grammar: load_state_dict 把存盘权重和 buffer 灌进模型。
    # load_state_dict loads saved weights and buffers.
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, task, device


def predict_audio(audio_path, cfg, model, task, device,
                  language="zh", threshold=0.0):
    """对一段新录音做端到端预测。
    Run end-to-end prediction on one new recording.

    返回 dict / Returns a dict:
      分类任务 / classification -> "label"（0 正常 normal / 1 MCI）和 "logit"
      回归任务 / regression -> "mmse_pred"（预测分数 / predicted score）
    """
    # 现场加载 Whisper 和 XLM-R（也可在外层加载好传进来，减少重复加载）
    # Load Whisper and XLM-R on the spot (they can be loaded outside and passed in).
    whisper_model = transcribe.load_whisper_model(
        cfg["whisper_model"], device
    )
    tokenizer, text_model = text_features.load_text_encoder(
        cfg["text_model"], device
    )

    # 三路特征复用训练缓存那套逻辑，保证口径一致
    # The three feature groups reuse the same logic as the training cache,
    # keeping the two sides consistent.
    feat = extract_features_for_audio(
        audio_path, language, cfg, whisper_model, tokenizer, text_model
    )
    audio_x, text_x, pause_x = feat["audio"], feat["text"], feat["pause"]
    segments = feat["segments"]

    # 单段录音也要加 batch 维，并配全 1 的掩码
    # A single recording needs a batch dim and an all-ones mask.
    with torch.no_grad():
        # 语法/Grammar: torch.from_numpy 转张量；.unsqueeze(0) 加批次维；
        # torch.ones(1,N) 造全 1 掩码（没有补齐，全是真实片段）。
        # from_numpy converts; unsqueeze adds the batch dim; torch.ones builds the mask.
        preds = model(
            torch.from_numpy(audio_x).unsqueeze(0).to(device),
            torch.from_numpy(text_x).unsqueeze(0).to(device),
            torch.from_numpy(pause_x).unsqueeze(0).to(device),
            torch.ones(1, len(segments)).to(device),
        )
    # 语法/Grammar: .item() 取单元素张量的 Python 数值。
    # item extracts a plain Python number.
    logit = float(preds["fused"].item())

    if task == "classification":
        return {"logit": logit, "label": int(logit >= threshold), "text": feat["result"].get("text", "")}
    return {"mmse_pred": logit, "text": feat["result"].get("text", "")}
