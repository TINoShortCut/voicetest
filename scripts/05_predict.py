"""步骤 5：对一段新录音做端到端预测。
Step 5: make an end-to-end prediction on one new recording.

用法 / Usage:
  python scripts/05_predict.py --task classification --audio data/raw/audio/p001_1.wav
  python scripts/05_predict.py --task regression     --audio data/raw/audio/p001_1.wav
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.predict import load_trained_model, predict_audio  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="预测新录音 / Predict a new recording")
    parser.add_argument(
        "--task", choices=["classification", "regression"], required=True
    )
    parser.add_argument("--audio", required=True, help="录音文件路径（相对项目根或绝对路径）/ Path to the recording (relative to project root or absolute)")
    parser.add_argument(
        "--language", default="auto", choices=["auto", "zh", "en"],
        help="auto=自动检测语言（默认）；zh=中文；en=英文",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.0, help="分类阈值，回归任务忽略 / Classification threshold; ignored for regression"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()

    audio_path = Path(args.audio)
    if not audio_path.is_absolute():
        audio_path = Path(cfg["project_root"]) / audio_path
    if not audio_path.exists():
        raise FileNotFoundError(f"找不到录音 / Recording not found {audio_path}")

    model_path = Path(cfg["model_dir"]) / f"best_{args.task}.pt"
    model, task, device = load_trained_model(model_path, cfg)
    # auto 映射成 None，交给 Whisper 自动检测 / map auto to None for Whisper detection
    language = None if args.language == "auto" else args.language
    result = predict_audio(
        audio_path, cfg, model, task, device,
        language=language, threshold=args.threshold,
    )

    print(f"\n转写文字 / Transcribed text: {result.get('text', '')}")
    if task == "classification":
        print(f"logit = {result['logit']:.4f}")
        print(f"预测标签 / Predicted label = {result['label']}（0=正常 / normal，1=MCI）")
    else:
        print(f"预测 MMSE 分数 / Predicted MMSE score = {result['mmse_pred']:.2f}")


if __name__ == "__main__":
    main()
