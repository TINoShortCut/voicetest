"""步骤 6：在独立测试集上评估（模型完全没见过的人）。
Step 6: evaluate on an independent test set (speakers the model never saw).

铁律 / Hard rules:
  1. 训练和调参全程不读测试表；这里只做一次前向推理。
     Training and tuning never read the test table; here we only run inference once.
  2. 分类阈值只能用模型里保存的“验证集记录”选出，然后固定，再用到测试集。
     The classification threshold is chosen only from the validation records
     saved in the model, then fixed and applied to the test set.
  3. 真实答案表 test_truth.csv 只在这一步读取；如果它不存在，就只导出预测、
     不算指标（可用于真正无标签的新数据）。
     The ground-truth table is read only here; if it is missing, we just export
     predictions without scoring (for genuinely unlabeled new data).

用法 / Usage:
  python scripts/06_test_evaluate.py --task classification
  python scripts/06_test_evaluate.py --task regression
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.data_adapter import load_standard_table  # noqa: E402
from src.dataset import RecordingDataset, collate_fn  # noqa: E402
from src.evaluate import (  # noqa: E402
    aggregate_regression,
    compute_classification_metrics,
    compute_regression_metrics,
    select_classification_threshold,
)
from src.predict import collect_dataset_predictions, load_trained_model  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="独立测试集评估 / Evaluate on the independent test set")
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    return parser.parse_args()


def attach_truth(records, truth_path, cfg):
    """用真实答案表按编号覆盖占位标签。
    Overwrite the placeholder labels by joining the ground-truth table on the id.

    真实答案表也是原始列名（tkdname/mmse/dx），先经适配层翻译，再合并。
    The truth table uses original columns (tkdname/mmse/dx); it is translated by
    the adapter first and then merged.
    """
    if not truth_path or not Path(truth_path).exists():
        return records, False

    pred_df = pd.DataFrame(records).drop(columns=["diagnosis", "mmse"])
    truth_std = load_standard_table(truth_path, cfg)
    truth_keep = truth_std[["recording_id", "diagnosis", "mmse"]]

    merged = pred_df.merge(truth_keep, on="recording_id", how="left")
    unmatched = merged[merged[["diagnosis", "mmse"]].isna().any(axis=1)]
    if len(unmatched) > 0:
        ids = unmatched["recording_id"].tolist()
        raise ValueError(f"这些录音在答案表里找不到 / These recordings have no truth row: {ids}")

    return merged.to_dict("records"), True


def export_predictions(records, cfg, task):
    """没有真实答案时，把预测结果导出成 csv，方便你之后自己对答案。
    When there is no ground truth, export predictions to a csv so you can score
    them later yourself.
    """
    out_dir = Path(cfg["figure_dir"]).parent  # outputs/
    out_path = out_dir / f"test_predictions_{task}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records)[["participant_id", "recording_id", "prediction"]].to_csv(
        out_path, index=False, encoding="utf-8-sig"
    )
    return out_path


def main():
    args = parse_args()
    cfg = load_config()

    test_table = cfg.get("test_metadata_path")
    if not test_table or not Path(test_table).exists():
        raise FileNotFoundError(f"找不到测试表 / Test table not found: {test_table}")

    model_path = Path(cfg["model_dir"]) / f"best_{args.task}.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到模型 / Model not found {model_path}，请先运行步骤 3 / run step 3 first"
        )

    model, task, device = load_trained_model(model_path, cfg)
    # 测试表只有 tkdname/age/sex，经适配层补出标准字段，标签先占位
    # The test table has only tkdname/age/sex; the adapter fills standard
    # fields and uses placeholder labels.
    test_meta = load_standard_table(test_table, cfg)
    test_loader = DataLoader(
        RecordingDataset(test_meta, cfg["feature_dir"]),
        batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn,
    )

    print(f"对测试集推理 / Inferring on the test set: {test_table}（共 {len(test_meta)} 条 / rows）")
    records = collect_dataset_predictions(model, test_loader, device)

    records, has_truth = attach_truth(records, cfg.get("test_truth_path"), cfg)
    if not has_truth:
        out_path = export_predictions(records, cfg, task)
        print("\n[提示] 没找到真实答案表，已只导出预测、不算指标。"
              f"\n[Note] No ground-truth table found; predictions exported without scoring: {out_path}")
        return

    if task == "classification":
        # 阈值来自验证集（checkpoint 里的 val_records），全程不看测试集
        # The threshold comes from the validation set (val_records in the
        # checkpoint); the test set is never looked at to choose it.
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        threshold, val_uar = select_classification_threshold(checkpoint["val_records"])
        metrics = compute_classification_metrics(records, threshold)

        print(f"\n验证集上固定的阈值 / Threshold fixed on validation = {threshold:.3f}"
              f"（验证 UAR / val UAR = {val_uar:.3f}）")
        print("测试集分类指标 / Test classification metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        aggregated = aggregate_regression(records)
        print("\n测试集按人平均结果 / Test results by participant (mean):")
        print(aggregated.to_string(index=False))

        metrics = compute_regression_metrics(aggregated)
        print("\n测试集回归指标 / Test regression metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
