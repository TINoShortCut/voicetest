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
                  language=None, threshold=0.0,
                  whisper_model=None, text_encoder=None):
    """对一段新录音做端到端预测。
    Run end-to-end prediction on one new recording.

    language=None 时自动检测语言（中英混合时用）；也可手动指定 "zh"/"en"。
    With language=None the language is auto-detected (for mixed data); or force "zh"/"en".

    大模型复用 / Reusing the big models:
      whisper_model / text_encoder 不传时，本函数自己加载（适合只预测一段）；
      批量预测时请在外面加载一次再传进来，避免每段重复加载。
      When whisper_model / text_encoder are omitted they are loaded here (fine for
      one file); for batch prediction load them once outside and pass them in.

    返回 dict / Returns a dict:
      分类任务 / classification -> "label"（0 正常 normal / 1 MCI）和 "logit"
      回归任务 / regression -> "mmse_pred"（预测分数 / predicted score）
    """
    # 大模型：传了就复用，没传才自己加载（这样单段老用法不变，批量又能省重复加载）
    # Reuse the big models if given; otherwise load them here (keeps the old
    # single-file usage unchanged while avoiding repeated loads in batch mode).
    if whisper_model is None:
        whisper_model = transcribe.load_whisper_model(
            cfg["whisper_model"], device
        )
    if text_encoder is None:
        text_encoder = text_features.load_text_encoder(
            cfg["text_model"], device
        )
    tokenizer, text_model = text_encoder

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


def predict_many(audio_items, cfg, model, task, device,
                 language=None, threshold=0.0):
    """对多段录音批量预测：Whisper 和 XLM-R 只加载一次，循环复用。
    Batch-predict many recordings: Whisper and XLM-R are loaded once and reused.

    参数 / Parameters
    ----
    audio_items : 列表，每项可以是一个音频路径；也可以是 (路径, 语言) 元组，
                  单独给某段指定 "zh"/"en"，语言为 None 时自动检测。
    audio_items : a list whose items are either an audio path, or a
                  (path, language) tuple to force "zh"/"en" per file (None = auto).
    其余参数和 predict_audio 相同 / The other args are the same as predict_audio.

    返回 / Returns: 一个 list，每项是 predict_audio 的结果并额外带 "audio_path"。
    A list of predict_audio results, each with an added "audio_path".
    """
    # 大模型在循环外只加载一次（这就是"生一次火，连续炒多道菜"）
    # Load the big models once outside the loop (one fire, many dishes).
    whisper_model = transcribe.load_whisper_model(
        cfg["whisper_model"], device
    )
    text_encoder = text_features.load_text_encoder(
        cfg["text_model"], device
    )

    results = []
    for item in audio_items:
        # 每项既可能是裸路径，也可能是 (路径, 语言)
        # Each item is either a bare path or a (path, language) tuple.
        if isinstance(item, tuple):
            audio_path, item_language = item
        else:
            audio_path, item_language = item, language

        out = predict_audio(
            audio_path, cfg, model, task, device,
            language=item_language, threshold=threshold,
            whisper_model=whisper_model, text_encoder=text_encoder,
        )
        out["audio_path"] = str(audio_path)
        results.append(out)
    return results


@torch.no_grad()
def collect_dataset_predictions(model, loader, device):
    """对一个 DataLoader 里的全部录音做纯推理，只收集主头分数，不算损失。
    Run pure inference over every recording in a DataLoader; collect only the
    main-head scores without computing any loss.

    用途：测试集没有可用标签（或只有占位标签），不能走训练时的 validate，
    所以单独写一个只前向、不打分的收集器。
    Purpose: the test set has no usable labels (only placeholders), so it cannot
    use the training-time validate; this collector only runs forward passes.

    返回每条录音一条记录 / Returns one record per recording, containing:
      participant_id、recording_id、prediction，以及 loader 带来的占位
      diagnosis/mmse（之后会被真实答案表覆盖）。
    """
    model.eval()
    records = []
    for batch in loader:
        preds = model(
            batch["audio"].to(device),
            batch["text"].to(device),
            batch["pause"].to(device),
            batch["mask"].to(device),
        )
        fused_output = preds["fused"].cpu()
        for i, participant_id in enumerate(batch["participant_ids"]):
            records.append(
                {
                    "participant_id": participant_id,
                    "recording_id": batch["recording_ids"][i],
                    "prediction": fused_output[i].item(),
                    # 占位标签，稍后用 test_truth.csv 覆盖 / placeholders, overwritten later
                    "diagnosis": batch["diagnosis"][i].item(),
                    "mmse": batch["mmse"][i].item(),
                }
            )
    return records
