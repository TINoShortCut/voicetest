"""把三路特征总装起来，每段录音保存一个 .npz 文件。
Assemble the three feature groups and save one .npz file per recording.

大模型（Whisper、XLM-R）跑得慢，所以只跑一次，把结果存成数字文件，
训练时直接读，不再重复计算。
The large models (Whisper, XLM-R) are slow, so they run only once; the results
are stored as numeric files that are read directly during training.

声音 embedding 与转写共用同一个 Whisper-medium 模型（论文 Fig. 1）。
The audio embedding and transcription share the same Whisper-medium model
(paper Fig. 1).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import text_features, transcribe
from src.features import extract_features_for_audio


def process_recording(row, cfg, whisper_model, text_encoder):
    """处理一段录音：转写 -> 三路特征 -> 保存 npz。
    Process one recording: transcription -> three feature groups -> save npz.

    参数 / Parameters
    ----
    row          : metadata.csv 的一行（pandas Series）
    row          : one row of metadata.csv (a pandas Series)
    whisper_model: 加载好的 Whisper 模型（转写 + 声音 embedding）
    whisper_model: the loaded Whisper model (transcription + audio embedding)
    text_encoder : (tokenizer, text_model) 元组
    text_encoder : a (tokenizer, text_model) tuple

    说明 / Note:
      停顿只做 log(1+x)；feature-wise z-score 在模型内部用训练集统计量完成，
      所以缓存阶段不需要（也不应该）偷看验证集信息。
      Pauses only get log(1+x) here; feature-wise z-score is done inside the
      model with training-set statistics, so the cache stage does not (and must
      not) peek at validation information.
    """
    project_root = Path(cfg["project_root"])
    audio_path = project_root / row["audio_path"]

    # 1. 转写（如果以前存过 JSON 就直接读，省时间）
    # 1. Transcription (read a previously saved JSON directly to save time).
    transcript_path = (
        Path(cfg["transcript_dir"]) / f"{row['recording_id']}.json"
    )
    if transcript_path.exists():
        result = transcribe.load_transcript(transcript_path)
    else:
        result = transcribe.transcribe_one(
            whisper_model, audio_path, language=row["language"]
        )
        transcribe.save_transcript(result, transcript_path)

    # 2. 三路特征（停顿/声音/文字）统一交给共享函数算，避免和预测那边写两份
    # 2. The three feature groups are computed in one shared function, so we do
    # not duplicate the logic that prediction also uses.
    tokenizer, text_model = text_encoder
    feat = extract_features_for_audio(
        audio_path, row["language"], cfg, whisper_model,
        tokenizer, text_model, result=result,
    )
    audio_x, text_x, pause_x = feat["audio"], feat["text"], feat["pause"]

    # 片段数理论上应该一致，不一致说明数据有问题，直接报错提醒
    # The segment counts should match; if not, raise an error to flag the data.
    if len(audio_x) != len(text_x):
        raise RuntimeError(
            f"{row['recording_id']} 声音片段数({len(audio_x)}) "
            f"和文字片段数({len(text_x)})不一致，请检查转写结果 / "
            f"audio segment count ({len(audio_x)}) and text segment count "
            f"({len(text_x)}) do not match, please check the transcription"
        )

    # 3. 打包保存
    # 3. Pack and save.
    save_path = Path(cfg["feature_dir"]) / f"{row['recording_id']}.npz"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        audio_features=audio_x,       # [N, 1024]
        text_features=text_x,         # [N, 768]
        pause_features=pause_x,       # [3]
        diagnosis=np.int64(row["diagnosis"]),
        mmse=np.float32(row["mmse"]),
        participant_id=str(row["participant_id"]),
        recording_id=str(row["recording_id"]),
    )
    return save_path


def process_all_recordings(cfg):
    """按 metadata.csv 批量处理全部录音。
    Process all recordings in a batch according to metadata.csv.
    """
    # metadata_path 已在 config.py 里转成绝对路径，直接用
    # metadata_path is already absolute (converted in config.py).
    metadata = pd.read_csv(cfg["metadata_path"])

    print("加载 Whisper（转写 + 声音 embedding）... / Loading Whisper (transcription + audio embedding) ...")
    whisper_model = transcribe.load_whisper_model(
        cfg["whisper_model"], cfg["device"]
    )
    print("加载 XLM-R 文字编码器 ... / Loading XLM-R text encoder ...")
    text_encoder = text_features.load_text_encoder(
        cfg["text_model"], cfg["device"]
    )

    saved = []
    # 语法/Grammar: .iterrows() 逐行遍历，返回"行号, 行"；行号用 _ 忽略。
    # iterrows walks rows one by one, yielding index and row; the index is ignored.
    for _, row in metadata.iterrows():
        print(f"处理 / Processing {row['recording_id']} ...")
        path = process_recording(row, cfg, whisper_model, text_encoder)
        saved.append(path)
    print(f"全部完成，共保存 {len(saved)} 个特征文件。 / All done; {len(saved)} feature files saved.")
    return saved
