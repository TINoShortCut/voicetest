"""步骤 2：批量提取三路特征，保存成 data/features/*.npz。
Step 2: extract the three sets of features in a batch and save them as
data/features/*.npz.

用法 / Usage:
  python scripts/02_extract_features.py                 # 训练表 + 测试表都处理 / both tables
  python scripts/02_extract_features.py --source train  # 只处理训练表 / training table only
  python scripts/02_extract_features.py --source test   # 只处理测试表 / test table only
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.build_cache import process_all_recordings  # noqa: E402
from src.config import load_config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="提取三路特征 / Extract the three feature groups")
    parser.add_argument(
        "--source",
        choices=["all", "train", "test"],
        default="all",
        help="all=训练表和测试表都处理；train=只训练表；test=只测试表",
    )
    return parser.parse_args()


def tables_to_process(cfg, source):
    """根据 --source 选出要处理的表（绝对路径），跳过不存在的表。
    Pick the tables to process (absolute paths) according to --source,
    skipping any table that does not exist.
    """
    mapping = {
        "train": cfg.get("train_metadata_path"),
        "test": cfg.get("test_metadata_path"),
    }
    if source == "all":
        candidates = [mapping["train"], mapping["test"]]
    else:
        candidates = [mapping[source]]

    result = []
    for table in candidates:
        if table and Path(table).exists():
            result.append(table)
        else:
            print(f"[跳过 / Skip] 表不存在 / table does not exist: {table}")
    return result


def main():
    args = parse_args()
    cfg = load_config()
    # 停顿在缓存阶段只做 log1p；feature-wise z-score 在模型内部用训练集统计量完成
    # Pauses only get log1p at the cache stage; feature-wise z-score is done
    # inside the model with training-set statistics.

    all_saved = []
    for table in tables_to_process(cfg, args.source):
        saved = process_all_recordings(cfg, metadata_path=table)
        all_saved.extend(saved)

    print("\n特征维度检查 / Feature dimension check:")
    import numpy as np

    for path in all_saved:
        data = np.load(path)
        print(
            f"  {path.name}: 声音 / audio {data['audio_features'].shape}, "
            f"文字 / text {data['text_features'].shape}, 停顿 / pause {data['pause_features'].shape}"
        )


if __name__ == "__main__":
    main()
