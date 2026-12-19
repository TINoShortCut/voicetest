"""Whisper 转写：把录音变成文字，并拿到每个词的开始/结束时间。
Whisper transcription: turn a recording into text and obtain the start/end
time of every word.

转写结果保存成 JSON，以后重复实验时直接读文件，不用再花时间跑模型。
The transcription result is saved as JSON, so later experiments can read the
file directly instead of spending time running the model again.
注意：Whisper 只当“翻译官”，它的参数不参与训练。
Note: Whisper only acts as a "translator"; its parameters do not take part in
training.
"""
import json
from pathlib import Path


def load_whisper_model(model_name="medium", device="cuda"):
    """加载 Whisper 模型。第一次运行会自动下载。
    Load the Whisper model. It is downloaded automatically on the first run.
    """
    # 语法/Grammar: import 写在函数内部，只有调用时才加载，加快程序启动。
    # An import inside the function runs only when called, speeding up startup.
    import whisper

    # 语法/Grammar: whisper.load_model(名字, device=设备) 加载模型；
    # 关键字参数 device= 用名字传参，位置更清晰。
    # whisper.load_model loads the model; the keyword argument device is named.
    return whisper.load_model(model_name, device=device)


def transcribe_one(model, audio_path, language=None):
    """转写一段录音。
    Transcribe one recording.

    参数 / Parameters
    ----
    model      : load_whisper_model 返回的模型
    model      : the model returned by load_whisper_model
    audio_path : 录音文件路径，例如 data/raw/audio/p001_1.wav
    audio_path : path to the recording, e.g. data/raw/audio/p001_1.wav
    language   : None=自动检测语言（中英混合时用）；也可手动指定 "zh" 中文 / "en" 英文
    language   : None = auto-detect (for mixed data); or force "zh"/"en"

    返回 Whisper 的原始 result，里面有 / Returns Whisper's raw result, which contains:
      text     : 整段文字 / the full text
      segments : 片段列表，每个片段含 start/end/text 和 words
      segments : a list of segments, each with start/end/text and words
    """
    # 语法/Grammar: model.transcribe(...) 是 Whisper 模型自带的方法，返回一个字典。
    # language=None 时 Whisper 会先检测语言再转写；word_timestamps 要求返回每个词的时间。
    # model.transcribe is a Whisper method returning a dict; with language=None Whisper
    # detects the language first; word_timestamps asks for per-word times.
    result = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,  # 关键：要求返回每个词的时间，停顿计算全靠它
        # Key: ask for per-word timestamps, which all pause calculations rely on.
    )
    return result


def collect_words(result):
    """从转写结果里抽出全部词，每个词只保留 start/end/word。
    Extract all words from the transcription result; keep only start/end/word
    for each word.

    不同版本 Whisper 的字段略有差异，这里做了兼容：
    某个片段没有词级时间时，就用片段本身的起止时间兜底。
    Fields differ slightly across Whisper versions, so this is made compatible:
    when a segment has no word-level timestamps, the segment's own start/end
    times are used as a fallback.
    """
    words = []
    # 语法/Grammar: result.get("segments", []) 取键；键不存在时返回第二个参数 []，
    # 比直接 result["segments"] 更安全（不会因缺键报错）。
    # .get returns the second argument if the key is missing, safer than ["segments"].
    for segment in result.get("segments", []):
        # 语法/Grammar: 空列表、空字符串在 if 里都算 False；这里判断有没有词级时间。
        # An empty list/string is False in an if; this checks for word-level times.
        if segment.get("words"):
            for w in segment["words"]:
                # 语法/Grammar: 这里造一个新字典，只保留 start/end/word 三个键。
                # This builds a new dict keeping only start/end/word.
                words.append(
                    {
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                        # 语法/Grammar: .strip() 去掉文字前后的空格和换行。
                        # .strip removes leading/trailing spaces and newlines.
                        "word": w.get("word", "").strip(),
                    }
                )
        else:
            words.append(
                {
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "word": segment.get("text", "").strip(),
                }
            )
    return words


def save_transcript(result, save_path):
    """把转写结果保存成 JSON（UTF-8，中文不转义）。
    Save the transcription result as JSON (UTF-8, Chinese characters kept as-is).
    """
    save_path = Path(save_path)
    # 语法/Grammar: .parent 取文件所在文件夹；.mkdir 建文件夹，
    # parents=True 上级不存在也一起建，exist_ok=True 已存在也不报错。
    # .parent is the containing folder; mkdir with parents/exist_ok builds it safely.
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        # 语法/Grammar: json.dump(字典, 文件) 写成 JSON；
        # ensure_ascii=False 直接写中文，indent=2 每层缩进 2 格。
        # json.dump writes JSON; ensure_ascii keeps Chinese readable; indent formats it.
        json.dump(result, f, ensure_ascii=False, indent=2)


def load_transcript(path):
    """读取之前保存的转写 JSON。
    Read a previously saved transcription JSON.
    """
    with open(path, "r", encoding="utf-8") as f:
        # 语法/Grammar: json.load(文件) 把 JSON 重新读成 Python 字典。
        # json.load reads JSON back into a Python dict.
        return json.load(f)
