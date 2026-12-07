"""步骤 1：批量转写 metadata 里的全部录音，结果存到 data/transcripts/。
Step 1: transcribe all recordings in the metadata in a batch; save the results
to data/transcripts/.
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.transcribe import (  # noqa: E402
    load_whisper_model,
    load_transcript,
    save_transcript,
    transcribe_one,
)


def main():
    cfg = load_config()
    metadata = pd.read_csv(Path(cfg["project_root"]) / cfg["metadata_path"])
    model = load_whisper_model(cfg["whisper_model"], cfg["device"])

    for _, row in metadata.iterrows():
        save_path = Path(cfg["transcript_dir"]) / f"{row['recording_id']}.json"
        if save_path.exists():
            print(f"跳过 / Skip {row['recording_id']}（已存在转写文件 / transcription already exists）")
            continue

        audio_path = Path(cfg["project_root"]) / row["audio_path"]
        if not audio_path.exists():
            print(f"[警告 / Warning] 找不到录音 / Recording not found {audio_path}，请先把录音放进去 / please add it first")
            continue

        print(f"转写 / Transcribing {row['recording_id']} ...")
        result = transcribe_one(model, audio_path, language=row["language"])
        save_transcript(result, save_path)
        print(f"  文字 / Text: {result.get('text', '')[:60]}")

    print("转写完成。/ Transcription complete.")


if __name__ == "__main__":
    main()
