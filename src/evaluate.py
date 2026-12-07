"""评估：把同一个人的多段录音汇总成一个结论，再算指标。
Evaluation: aggregate the multiple recordings of one participant into a single
conclusion, then compute metrics.

论文 III.C 的聚合规则 / Aggregation rules in paper III.C:
  分类：majority voting（硬投票）——每段录音先过阈值判成 0/1，再按人少数服从多数。
  Classification: majority voting (hard vote) — each recording is first turned
  into 0/1 by the threshold, then majority rule per participant.
  回归：mean aggregation——同一人的预测分数取平均。
  Regression: mean aggregation — average the predicted scores per participant.

分类阈值只能在验证集上选，然后固定不动，不能看测试集调阈值。
The classification threshold can only be chosen on the validation set and then
kept fixed; it must not be tuned by looking at the test set.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    recall_score,
)


def aggregate_regression(records):
    """回归：把逐条录音的预测按人取平均。
    Regression: average per-recording predictions by participant.
    """
    # 语法/Grammar: pd.DataFrame(records) 把字典列表转成 DataFrame。
    # pd.DataFrame turns a list of dicts into a DataFrame.
    df = pd.DataFrame(records)
    # 语法/Grammar: .groupby("participant_id") 按说话人把行分组。
    # groupby splits rows into groups by participant.
    rows = []
    for participant_id, group in df.groupby("participant_id"):
        rows.append(
            {
                # 语法/Grammar: group["prediction"].mean() 对该组这一列求平均。
                # .mean averages this column within the group.
                "participant_id": participant_id,
                "mean_prediction": group["prediction"].mean(),
                # 语法/Grammar: .iloc[0] 取该组第一条；同一人标签相同，取第一条即可。
                # iloc[0] takes the first row; labels are identical for one person.
                "diagnosis": group["diagnosis"].iloc[0],
                "mmse": group["mmse"].iloc[0],
                "n_recordings": len(group),
            }
        )
    return pd.DataFrame(rows)


def hard_vote_by_participant(records, threshold):
    """分类硬投票：每段 logit 先过阈值变 0/1，再按人多数决。
    Classification hard vote: each recording's logit becomes 0/1 by the
    threshold, then majority rule per participant.

    平票时用该人的平均 logit 与阈值比较来打破平局。
    On a tie, the person's mean logit is compared with the threshold to break it.
    """
    df = pd.DataFrame(records)
    rows = []
    for participant_id, group in df.groupby("participant_id"):
        # 语法/Grammar（pandas）: 整列与阈值比较，得到布尔列；.astype(int) 转成 0/1。
        # Comparing a column gives booleans; astype(int) turns them into 0/1.
        segment_labels = (group["prediction"] >= threshold).astype(int)
        votes_for_one = int(segment_labels.sum())
        votes_total = len(segment_labels)

        if votes_for_one * 2 == votes_total:
            # 平票：用平均 logit 决定
            # Tie: decide by the mean logit.
            hard_label = int(group["prediction"].mean() >= threshold)
        else:
            hard_label = int(votes_for_one > votes_total / 2)

        rows.append(
            {
                "participant_id": participant_id,
                "hard_label": hard_label,
                "mean_logit": group["prediction"].mean(),
                "diagnosis": group["diagnosis"].iloc[0],
                "mmse": group["mmse"].iloc[0],
                "n_recordings": votes_total,
            }
        )
    return pd.DataFrame(rows)


def select_classification_threshold(records):
    """在验证集上挑一个让 UAR（宏平均召回率）最高的阈值（硬投票口径）。
    Pick the threshold giving the highest UAR (macro recall) on the validation
    set, using the hard-vote aggregation.
    """
    # 语法/Grammar: np.linspace(-5,5,101) 在 -5 到 5 间等距造 101 个候选阈值（每 0.1 一个）。
    # linspace creates 101 evenly spaced candidate thresholds.
    candidates = np.linspace(-5, 5, 101)
    y_true = pd.DataFrame(records)["diagnosis"]
    best_threshold, best_uar = 0.0, -1.0

    for threshold in candidates:
        voted = hard_vote_by_participant(records, threshold)
        # 语法/Grammar（sklearn）: recall_score 算召回率；average="macro" 两类平均=UAR；
        # zero_division=0 某类没被预测时给 0 而不报错。
        # recall_score with macro average gives UAR; zero_division avoids errors.
        uar = recall_score(
            voted["diagnosis"], voted["hard_label"],
            average="macro", zero_division=0,
        )
        if uar > best_uar:
            best_uar, best_threshold = uar, float(threshold)
    return best_threshold, float(best_uar)


def compute_classification_metrics(records, threshold):
    """按固定阈值硬投票，算分类指标：UAR、准确率、F1。
    Hard-vote at the fixed threshold and compute UAR, accuracy and F1.
    """
    voted = hard_vote_by_participant(records, threshold)
    y_true = voted["diagnosis"].to_numpy()  # 语法/Grammar: .to_numpy() 把 pandas 列转成 NumPy 数组。
    y_pred = voted["hard_label"].to_numpy()

    return {
        # 语法/Grammar（sklearn）: accuracy_score 准确率；f1_score 综合精确率与召回率。
        # accuracy_score and f1_score compute the classification metrics.
        "UAR": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
    }


def compute_regression_metrics(aggregated):
    """算回归指标：RMSE（预测分数和真实分数差多少）和 R²。
    Compute RMSE (how far predictions are from the true scores) and R².
    """
    y_true = aggregated["mmse"].to_numpy()
    y_pred = aggregated["mean_prediction"].to_numpy()

    return {
        # 语法/Grammar: mean_squared_error 算均方误差，np.sqrt 开根号得 RMSE；r2_score 算 R²。
        # sqrt of mean_squared_error gives RMSE; r2_score gives R².
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }
