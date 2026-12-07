"""停顿模块的单元测试：用手算过的例子验证代码没算错。
Unit tests for the pause module: use hand-calculated examples to verify the
code computes correctly.

在项目根目录运行 / Run from the project root: pytest tests/test_pauses.py -v
"""
import numpy as np

from src.pauses import (
    calculate_gaps,
    extract_pause_features,
    log1p_pause_features,
    transform_pause_features,
)


def test_calculate_gaps_basic():
    # 三个词：0.0-0.4，0.4-0.9，2.4-2.9
    # Three words: 0.0-0.4, 0.4-0.9, 2.4-2.9.
    words = [
        {"start": 0.0, "end": 0.4, "word": "a"},
        {"start": 0.4, "end": 0.9, "word": "b"},
        {"start": 2.4, "end": 2.9, "word": "c"},
    ]
    gaps = calculate_gaps(words)
    # 空白分别是 0.4-0.4=0，2.4-0.9=1.5
    # The gaps are 0.4-0.4=0 and 2.4-0.9=1.5.
    np.testing.assert_allclose(gaps, [0.0, 1.5], atol=1e-6)


def test_calculate_gaps_negative_becomes_zero():
    # 时间戳重叠（负数）时按 0 处理
    # Overlapping timestamps (a negative gap) are treated as 0.
    words = [
        {"start": 0.0, "end": 1.0, "word": "a"},
        {"start": 0.8, "end": 1.5, "word": "b"},
    ]
    gaps = calculate_gaps(words)
    np.testing.assert_allclose(gaps, [0.0], atol=1e-6)


def test_extract_pause_features_manual_example():
    # 方案里的手算例子：[0, 0.5, 1.5]
    # The worked example from the plan: [0, 0.5, 1.5].
    features = extract_pause_features(np.array([0.0, 0.5, 1.5], dtype=np.float32))
    assert features.shape == (3,)
    np.testing.assert_allclose(features[0], 1 / 3, atol=1e-6)   # 长停顿比例 / long pause ratio
    np.testing.assert_allclose(features[1], 2 / 3, atol=1e-6)   # 平均停顿 / mean pause
    np.testing.assert_allclose(features[2], 1.4, atol=1e-6)     # 第95百分位 / 95th percentile


def test_extract_pause_features_empty():
    features = extract_pause_features(np.array([], dtype=np.float32))
    np.testing.assert_allclose(features, [0.0, 0.0, 0.0])


def test_log1p_and_transform_shapes():
    features = np.array([[0.0, 0.5, 1.5]], dtype=np.float32)
    logged = log1p_pause_features(features)
    assert logged.shape == features.shape
    # log1p(0) 应该等于 0 / log1p(0) should equal 0.
    np.testing.assert_allclose(logged[0, 0], 0.0, atol=1e-6)

    mean = logged.mean(axis=0)
    std = np.maximum(logged.std(axis=0), 1e-6)
    standardized = transform_pause_features(logged, mean, std)
    assert standardized.shape == features.shape
