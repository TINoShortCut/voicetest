"""数据适配层：把你手上原始 csv 的列名（tkdname / age / sex / mmse / dx）
统一翻译成项目内部使用的标准字段，下游代码只认标准字段。
Data adapter: translate the original csv columns (tkdname / age / sex / mmse /
dx) into the standard fields used inside the project; downstream code only sees
the standard fields.

这样做的好处 / Why:
  你不用手工改 csv、不用重排列；所有列名差异都集中在这一个文件处理，
  训练、缓存、测试各自的代码不用重复写映射。
  You do not need to edit or reorder the csv by hand; all column differences are
  handled in this one place instead of being duplicated across training, caching
  and testing.
"""
from pathlib import Path
import re

import pandas as pd

# 原始 csv 的列名 / Original csv column names
COL_ID = "tkdname"    # 录音/受试者标识 / recording or participant identifier
COL_AGE = "age"       # 年龄 / age（当前模型不使用，保留即可 / unused by the model for now）
COL_SEX = "sex"       # 性别 / sex（同上 / likewise unused）
COL_MMSE = "mmse"     # MMSE 分数 / MMSE score
COL_DX = "dx"         # 诊断，正常填 NC / diagnosis; NC means normal

# 这些写法都当作“正常（不是 MCI）”，其余取值一律视为 MCI（标签 1）。
# 忽略大小写和前后空格，方便兼容 nc、Nc、NC 等写法。
# Any of these means normal (not MCI); every other value is treated as MCI (1).
# Case and surrounding spaces are ignored so nc/Nc/NC all work.
NORMAL_LABELS = {"NC"}

# tkdname / wav 文件名形如 taukdial-162-3：前缀-人编号-段编号。
# 162 是“人”，3 是这个人的第 3 段录音；同一个人有多段，必须归到同一个 participant_id。
# tkdname / wav names look like taukdial-162-3: prefix-participant-segment.
# 162 is the person and 3 is that person's third recording; the multiple
# recordings of one person must share the same participant_id.
NAME_PATTERN = re.compile(r"^(?P<prefix>.+)-(?P<participant>\d+)-(?P<segment>\d+)$")

# 翻译后的标准列名，和项目里其他代码对齐
# Standard columns after translation, aligned with the rest of the project.
STANDARD_COLUMNS = [
    "recording_id",
    "participant_id",
    "audio_path",
    "language",
    "diagnosis",
    "mmse",
]


def dx_to_label(value):
    """把 dx 文字翻译成 0/1：NC -> 0，其他 -> 1。
    Convert dx text to 0/1: NC -> 0, anything else -> 1.
    """
    if pd.isna(value):
        # 训练/答案表的标签不能含糊，空值直接报错而不是乱猜
        # A label in a training/truth table must not be ambiguous; raise instead of guessing.
        raise ValueError("发现一行 dx 为空 / Found a row with an empty dx, cannot decide the label")
    text = str(value).strip().upper()
    return 0 if text in NORMAL_LABELS else 1


def strip_audio_suffix(tkdname, cfg):
    """去掉 tkdname 末尾可能已经带着的音频后缀，返回不带后缀的主干。
    Remove an audio suffix that tkdname may already carry and return the stem.

    taukdial-002-1.wav -> taukdial-002-1；本来不带后缀则原样返回。
    taukdial-002-1.wav -> taukdial-002-1; returned unchanged if there is no suffix.
    这样既避免拼出 .wav.wav，也让后面的正则能正确匹配。
    This avoids a .wav.wav path and lets the regex below match correctly.
    """
    suffix = cfg.get("audio_suffix", ".wav")
    if tkdname.lower().endswith(suffix.lower()):
        return tkdname[: -len(suffix)]
    return tkdname


def parse_participant(tkdname):
    """从 tkdname 拆出“人的编号”：taukdial-162-3 -> 162。
    Extract the participant id from tkdname: taukdial-162-3 -> 162.
    """
    match = NAME_PATTERN.match(tkdname)
    if not match:
        # 格式不符就明确报错，而不是静默把每段当成不同的人
        # Raise clearly on an unexpected format instead of silently treating each
        # segment as a different person.
        raise ValueError(
            f"无法从 tkdname 解析出人编号 / Cannot parse participant from tkdname: {tkdname}；"
            "期望形如 / expected something like taukdial-162-3"
        )
    return match.group("participant")


def build_audio_path(tkdname, cfg):
    """根据 tkdname 拼出 wav 相对项目根的路径：默认 audio_dir/tkdname.后缀。
    Build the wav path relative to the project root from tkdname: by default
    audio_dir/tkdname.suffix.
    """
    project_root = Path(cfg["project_root"])
    audio_dir = Path(cfg["audio_dir"])
    suffix = cfg.get("audio_suffix", ".wav")

    # 算出 audio_dir 相对项目根的路径，保持和旧代码一样用“相对路径”
    # Compute audio_dir relative to the project root, keeping relative paths like the old code.
    try:
        rel_dir = audio_dir.relative_to(project_root)
    except ValueError:
        # 万一音频目录不在项目根下，退回只取目录名
        # Fall back to the folder name if the audio dir is outside the project root.
        rel_dir = Path(audio_dir.name)

    rel_path = rel_dir / f"{tkdname}{suffix}"
    # 统一用正斜杠，Windows 上 pandas/路径也能识别
    # Use forward slashes; they also work on Windows.
    return str(rel_path).replace("\\", "/")


def standardize(raw, cfg):
    """把原始 DataFrame 翻译成标准 DataFrame。
    Translate an original DataFrame into the standard DataFrame.

    测试表没有 mmse/dx 列时，自动填占位 0（不参与训练，之后会被真实答案覆盖）。
    When the test table lacks mmse/dx, placeholders 0 are filled (not used in
    training; overwritten by the ground-truth table later).
    """
    if COL_ID not in raw.columns:
        raise ValueError(f"csv 缺少必需列 / The csv is missing the required column: {COL_ID}")

    # 自动检测时语言用 None（Whisper 会自己判断中英）；关闭时才用配置里的默认语言
    # Use None for auto-detection (Whisper decides zh/en); otherwise use the configured default.
    if cfg.get("auto_detect_language", False):
        language = None
    else:
        language = cfg.get("default_language", "en")
    rows = []
    for _, row in raw.iterrows():
        raw_id = str(row[COL_ID]).strip()
        # 先剥掉可能重复的后缀，再用统一主干做编号、归并和拼路径
        # First strip a possibly duplicated suffix, then use the common stem for
        # the id, participant grouping and path.
        tkdname = strip_audio_suffix(raw_id, cfg)
        diagnosis = dx_to_label(row[COL_DX]) if COL_DX in raw.columns else 0
        mmse = float(row[COL_MMSE]) if COL_MMSE in raw.columns else 0.0

        rows.append(
            {
                "recording_id": tkdname,                        # 主干，一段录音一个，npz 命名干净唯一
                "participant_id": parse_participant(tkdname),   # 只取人编号，同一人的多段归到一起
                "audio_path": build_audio_path(tkdname, cfg),
                "language": language,                           # 原始表没有语言列，用配置里的默认值
                "diagnosis": diagnosis,
                "mmse": mmse,
            }
        )
    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)


def load_standard_table(path, cfg):
    """读 csv 并直接返回标准化后的 DataFrame。
    Read a csv and return the standardized DataFrame directly.
    """
    return standardize(pd.read_csv(path), cfg)
