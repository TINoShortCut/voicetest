"""步骤 3：训练模型。
Step 3: train the model.

用法 / Usage:
  python scripts/03_train.py --task classification
  python scripts/03_train.py --task regression
  # 中断后接着跑（加 --resume）/ continue after an interruption (add --resume)
  python scripts/03_train.py --task classification --resume
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.train import fit  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="训练多模态模型 / Train the multimodal model")
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        required=True,
        help="classification=分类任务 / classification task; regression=MMSE 回归任务 / MMSE regression task",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从上次中断的断点接着跑；没有断点时自动从头开始",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    fit(cfg, args.task, resume=args.resume)


if __name__ == "__main__":
    main()
