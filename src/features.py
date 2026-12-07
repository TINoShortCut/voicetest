"""共享的特征提取：一段录音 -> 三路特征（停顿、声音、文字）。
Shared feature extraction: one recording -> three feature groups (pauses, audio,
text).

训练缓存（build_cache）和预测（predict）都要走同一套特征提取，
放在这里保证两边口径一致，以后改特征只改这一处。
Both the training cache (build_cache) and prediction (predict) run the same
feature extraction, so it lives here to keep the two sides consistent; change
features in one place only.
"""
from src import audio_features, pauses, text_features, transcribe


def extract_features_for_audio(
    audio_path, language, cfg, whisper_model, tokenizer, text_model, result=None
):
    """一段录音 -> 三路特征。

    参数 / Parameters
    ----
    audio_path   : 录音文件路径
    audio_path   : path to the recording
    language     : "zh" 或 "en"
    language     : "zh" or "en"
    cfg          : load_config() 得到的配置字典
    cfg          : the config dict from load_config()
    whisper_model: 已加载的 Whisper 模型（转写 + 声音 embedding）
    whisper_model: the loaded Whisper model (transcription + audio embedding)
    tokenizer    : XLM-R 分词器
    tokenizer    : XLM-R tokenizer
    text_model   : XLM-R 模型
    text_model   : XLM-R model
    result       : 可选，已经转写好的 Whisper 结果；不传就现场转写（省一次重复转写）
    result       : optional, an already-transcribed Whisper result; if omitted,
                   transcription runs on the spot.

    返回 / Returns
    ----
    dict，含 "audio" [N,1024]、"text" [N,768]、"pause" [3]、
    "segments"（Whisper 片段列表）、"result"（原始转写结果）。
    dict with "audio" [N,1024], "text" [N,768], "pause" [3], "segments"
    (Whisper segment list), and "result" (the raw transcription result).
    """
    # 1. 转写：result 已给就复用，否则现场转写
    # 1. Transcription: reuse result if given, otherwise transcribe now.
    if result is None:
        result = transcribe.transcribe_one(
            whisper_model, audio_path, language=language
        )
    segments = result.get("segments", [])
    words = transcribe.collect_words(result)

    # 2. 停顿特征：词间空白 -> 三个统计量 -> log(1+x)
    # 2. Pause features: gaps -> three statistics -> log(1+x).
    pause_x = pauses.log1p_pause_features(
        pauses.extract_pause_features(pauses.calculate_gaps(words))
    )

    # 3. 声音特征：同一个 Whisper 模型的 encoder 出 embedding
    # 3. Audio features: embeddings from the same Whisper model's encoder.
    waveform = audio_features.load_audio(audio_path, cfg["sample_rate"])
    audio_x = audio_features.extract_whisper_embeddings(
        whisper_model, waveform, segments, cfg["device"]
    )

    # 4. 文字特征
    # 4. Text features.
    segment_texts = [seg.get("text", "") for seg in segments]
    text_x = text_features.extract_text_features(
        segment_texts, tokenizer, text_model, cfg["device"]
    )

    return {
        "audio": audio_x,
        "text": text_x,
        "pause": pause_x,
        "segments": segments,
        "result": result,
    }
