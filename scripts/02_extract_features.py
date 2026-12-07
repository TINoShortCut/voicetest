"""步骤 2：批量提取三路特征，保存成 data/features/*.npz。
Step 2: extract the three sets of features in a batch and save them as
data/features/*.npz.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.build_cache import process_all_recordings  # noqa: E402
from src.config import load_config  # noqa: E402


def main():
    cfg = load_config()
    # 停顿在缓存阶段只做 log1p；feature-wise z-score 在模型内部用训练集统计量完成
    # Pauses only get log1p at the cache stage; feature-wise z-score is done
    # inside the model with training-set statistics.
    saved = process_all_recordings(cfg)

    print("\n特征维度检查 / Feature dimension check:")
    import numpy as np

    for path in saved:
        data = np.load(path)
        print(
            f"  {path.name}: 声音 / audio {data['audio_features'].shape}, "
            f"文字 / text {data['text_features'].shape}, 停顿 / pause {data['pause_features'].shape}"
        )


if __name__ == "__main__":
    main()
