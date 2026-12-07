"""步骤 4：加载最佳模型，按人汇总并计算指标。
Step 4: load the best model, aggregate by participant and compute metrics.

用法 / Usage:
  python scripts/04_evaluate.py --task classification
  python scripts/04_evaluate.py --task regression

说明：迷你测试版说话人很少，训练时保存的 val_records 就是验证集本身，
所以这里的指标只用于验证“代码流程对不对”。
正式实验必须有独立测试集：阈值在验证集选好后固定，再去测试集上算。
Note: the mini version has very few speakers, and the saved val_records are the
validation set itself, so the metrics only verify that the code flow is correct.
A formal experiment must have an independent test set: the threshold is chosen
and fixed on the validation set, then used on the test set.
"""
import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.evaluate import (  # noqa: E402
    aggregate_regression,
    compute_classification_metrics,
    compute_regression_metrics,
    hard_vote_by_participant,
    select_classification_threshold,
)


def parse_args():
    parser = argparse.ArgumentParser(description="评估模型 / Evaluate the model")
    parser.add_argument(
        "--task", choices=["classification", "regression"], required=True
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    model_path = Path(cfg["model_dir"]) / f"best_{args.task}.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到模型文件 / Model file not found {model_path}，请先运行步骤 3 / run step 3 first"
        )

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    records = checkpoint["val_records"]

    if args.task == "classification":
        # 先看硬投票汇总表
        # First show the hard-vote aggregation table.
        threshold, best_uar = select_classification_threshold(records)
        voted = hard_vote_by_participant(records, threshold)
        print("\n按人硬投票结果 / Results by participant (hard vote):")
        print(voted.to_string(index=False))

        metrics = compute_classification_metrics(records, threshold)
        print(
            f"\n验证集上选出的阈值 / Threshold selected on validation set = {threshold:.3f}"
            f"（当时 UAR / UAR then = {best_uar:.3f}）"
        )
        print("分类指标 / Classification metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        aggregated = aggregate_regression(records)
        print("\n按人平均结果 / Results by participant (mean):")
        print(aggregated.to_string(index=False))

        metrics = compute_regression_metrics(aggregated)
        print("\n回归指标 / Regression metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
