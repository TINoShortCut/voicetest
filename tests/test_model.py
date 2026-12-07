"""模型结构测试：喂随机数字，检查输入输出形状和零初始化是否正确。
Model architecture tests: feed random numbers and check shapes and whether the
zero initialization is correct.

在项目根目录运行 / Run from the project root: pytest tests/test_model.py -v
"""
import numpy as np
import torch

from src.config import load_config
from src.losses import multi_head_loss
from src.model import MultiModalModel


def _make_stats(cfg):
    """构造测试用归一化统计量（mean=0, std=1）。
    Build normalization statistics for testing (mean=0, std=1).
    """
    return {
        "audio_mean": np.zeros(cfg["audio_dim"], dtype=np.float32),
        "audio_std": np.ones(cfg["audio_dim"], dtype=np.float32),
        "text_mean": np.zeros(cfg["text_dim"], dtype=np.float32),
        "text_std": np.ones(cfg["text_dim"], dtype=np.float32),
        "pause_mean": np.zeros(3, dtype=np.float32),
        "pause_std": np.ones(3, dtype=np.float32),
    }


def _make_fake_batch(cfg, n_segments=5, batch_size=2):
    """造一批假数据，形状和真实特征一致。
    Create a batch of fake data with the same shapes as real features.
    """
    return {
        "audio": torch.randn(batch_size, n_segments, cfg["audio_dim"]),
        "text": torch.randn(batch_size, n_segments, cfg["text_dim"]),
        "pause": torch.randn(batch_size, 3),
        "mask": torch.ones(batch_size, n_segments),
    }


def test_forward_shapes_classification():
    cfg = load_config()
    model = MultiModalModel("classification", cfg, _make_stats(cfg))
    batch = _make_fake_batch(cfg)
    preds = model(batch["audio"], batch["text"], batch["pause"], batch["mask"])

    for key in ("fused", "audio", "text"):
        assert preds[key].shape == (2,)


def test_forward_shapes_regression():
    cfg = load_config()
    model = MultiModalModel("regression", cfg, _make_stats(cfg))
    batch = _make_fake_batch(cfg, n_segments=3, batch_size=1)
    preds = model(batch["audio"], batch["text"], batch["pause"], batch["mask"])
    assert preds["fused"].shape == (1,)


def test_timing_last_layer_zero_initialized():
    # 训练刚开始时，停顿支路最后一层必须是 0
    # At the start, the last layer of the pause branch must be zero.
    cfg = load_config()
    model = MultiModalModel("classification", cfg, _make_stats(cfg))
    last_layer = model.timing.net[-1]
    assert torch.count_nonzero(last_layer.weight) == 0
    assert torch.count_nonzero(last_layer.bias) == 0


def test_masked_positions_do_not_break_pooling():
    # 补齐位置（mask=0）不应让注意力池化报错
    # Padded positions (mask=0) should not make attention pooling crash.
    cfg = load_config()
    model = MultiModalModel("classification", cfg, _make_stats(cfg))
    batch = _make_fake_batch(cfg, n_segments=6, batch_size=2)
    batch["mask"][1, 4:] = 0  # 第二条录音只有 4 个真实片段 / the second recording has only 4 real segments
    preds = model(batch["audio"], batch["text"], batch["pause"], batch["mask"])
    assert torch.isfinite(preds["fused"]).all()


def test_loss_returns_scalar():
    cfg = load_config()
    model = MultiModalModel("classification", cfg, _make_stats(cfg))
    batch = _make_fake_batch(cfg)
    preds = model(batch["audio"], batch["text"], batch["pause"], batch["mask"])
    targets = torch.tensor([0.0, 1.0])
    loss, parts = multi_head_loss(preds, targets, "classification")
    assert loss.dim() == 0  # 标量 / scalar
    assert set(parts.keys()) == {"fused", "audio", "text"}
