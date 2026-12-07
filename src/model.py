"""模型结构：三路信息（声音、文字、停顿）融合的多模态小模型，尽量贴合论文。
Model architecture: a small multimodal model fusing three sources (audio,
text, pauses), kept as close to the paper as possible.

整体流程（像三条小河汇进一个湖）/ Overall flow (like three streams into one lake):
  声音 [N,1024] -> z-score 归一化 -> 两层 MLP 投影到256 -> 注意力池化 -> 声音总结 a [256]
  Audio [N,1024] -> z-score -> two-layer MLP to 256 -> attention pooling -> audio summary a [256]
  文字 [N,768]  -> z-score 归一化 -> 两层 MLP 投影到256 -> 注意力池化 -> 文字总结 t [256]
  Text [N,768] -> z-score -> two-layer MLP to 256 -> attention pooling -> text summary t [256]
  a 和 t 拼接 [512] -> 线性层+ReLU+Dropout -> 主干 h_base [256]
  Concatenate a and t [512] -> linear + ReLU + Dropout -> backbone h_base [256]
  停顿 [3]（已 log1p）-> z-score -> 小网络 -> 修正量 delta [256]（最后一层初始化为0）
  Pauses [3] (already log1p) -> z-score -> small network -> correction delta [256]
  最终表示 / final representation r = h_base + alpha * delta

归一化统计量 / Normalization statistics:
  用 register_buffer 保存训练集上的 mean/std，会随模型一起存盘，
  预测时自动与训练保持一致，不用单独管理。
  Training-set mean/std are stored with register_buffer and saved together with
  the model, so prediction automatically matches training without separate handling.

训练时一次输出三个头（可用 config 的 use_aux_heads 关掉陪练头）/ Three heads during training (the auxiliary heads can be turned off via use_aux_heads):
  fused_head：看全部信息（主头，预测时只用它）
  fused_head: all information (main head; the only one used at prediction)
  audio_head：只看声音（陪练）
  audio_head: audio only (training partner)
  text_head ：只看文字（陪练）
  text_head: text only (training partner)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """注意力池化：自动给每个片段打“重要性分数”，加权求和成一个总结。
    Attention pooling: assign each segment an "importance score" and produce a
    summary through a weighted sum.

    输入 / Input  [B, N, dim]：B 批录音，每段 N 个片段，每个片段 dim 个数字
    [B, N, dim]: a batch of B recordings, each with N segments, each with dim
    numbers.
    输出 / Output [B, dim]
    """

    def __init__(self, dim):
        # 语法/Grammar: super().__init__() 调用父类 nn.Module 的初始化，必须写。
        # super().__init__ runs the parent nn.Module initializer; it is required.
        super().__init__()
        # 语法/Grammar: nn.Linear(输入维, 输出维) 建一个全连接层，内部有权重和偏置。
        # nn.Linear creates a fully connected layer with weights and biases.
        self.score_layer = nn.Linear(dim, 1)

    def forward(self, x, mask):
        # x: [B, N, dim]; mask: [B, N], where 1 means a real segment and 0
        # means padded blank space.
        # 语法/Grammar: 线性层输出 [B,N,1]；.squeeze(-1) 去掉最后大小为 1 的维度，变 [B,N]。
        # The linear layer gives [B,N,1]; squeeze removes the last dim to get [B,N].
        scores = self.score_layer(x).squeeze(-1)  # [B, N]
        # 语法/Grammar: .masked_fill(条件, 值) 把满足条件的位置填成指定值；
        # 补齐位置填 -1e9（科学计数法，-10 亿），softmax 后权重几乎为 0。
        # masked_fill replaces matching positions; -1e9 gives near-zero weight after softmax.
        scores = scores.masked_fill(mask == 0, -1e9)
        # 语法/Grammar: F.softmax(..., dim=-1) 沿最后一维把分数转成"和为 1"的比例。
        # softmax turns scores into proportions that sum to 1 along the last dim.
        weights = F.softmax(scores, dim=-1)       # [B, N]，每行加起来等于 1
        # [B, N]; each row sums to 1.
        # 语法/Grammar（广播）: unsqueeze 加一维后，每个权重乘到该片段所有数字；sum(dim=1) 加权求和。
        # Broadcasting multiplies each weight across the segment; sum gives a weighted total.
        return (x * weights.unsqueeze(-1)).sum(dim=1)  # [B, dim]


class TimingResidual(nn.Module):
    """停顿小网络：把 3 个停顿数字变成 256 维的“修正量”。
    Pause sub-network: turn the 3 pause numbers into a 256-dimensional
    "correction".

    最后一层的权重和偏置都初始化为 0，所以训练刚开始时 delta 全是 0，
    模型先学声音和文字，停顿这条支路再慢慢发挥作用。
    The last layer's weights and biases are initialized to zero, so delta is all
    zeros at the start; the model first learns audio and text, and the pause
    branch only gradually takes effect.
    """

    def __init__(self, pause_dim=3, hidden_dim=32, out_dim=256):
        super().__init__()
        # 语法/Grammar: nn.Sequential 把多层按顺序串起来，数据自动依次流过。
        # nn.Sequential chains layers; data flows through them in order.
        self.net = nn.Sequential(
            nn.Linear(pause_dim, hidden_dim),
            nn.ReLU(),  # 语法/Grammar: ReLU 规则=负数变 0、正数不变，让模型能学非线性关系。
            nn.Linear(hidden_dim, out_dim),
        )
        # 语法/Grammar: self.net[-1] 取最后一层；nn.init.zeros_ 把权重/偏置全部填 0。
        # net[-1] is the last layer; nn.init.zeros_ zeroes its weights and biases.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)  # [B, out_dim]


class MultiModalModel(nn.Module):
    """完整的多模态模型。task 决定做分类还是回归，两个任务分开训练。
    The full multimodal model. task decides classification or regression; the
    two tasks are trained separately.
    """

    def __init__(self, task, cfg, stats):
        """
        参数 / Parameters
        ----
        task  : "classification"（分类，输出 MCI/正常的 logit）
                或 "regression"（回归，输出 MMSE 分数）
        task  : "classification" (MCI/normal logit) or "regression" (MMSE score)
        cfg   : load_config() 得到的配置字典
        cfg   : the config dict from load_config()
        stats : compute_feature_stats() 得到的训练集归一化统计量
        stats : training-set normalization statistics from compute_feature_stats()
        """
        super().__init__()
        # 语法/Grammar: assert 条件 在条件不成立时直接报错，强制 task 合法。
        # assert raises an error if the condition fails, enforcing a valid task.
        assert task in ("classification", "regression")
        self.task = task
        project_dim = cfg["project_dim"]
        self.alpha = cfg["alpha"]
        # 是否启用两个陪练头（音频头、文字头）。true=论文三头；false=只训练主头，更简单。
        # Whether to enable the two auxiliary heads. true = paper's three heads;
        # false = only the main head (simpler).
        self.use_aux_heads = cfg.get("use_aux_heads", True)

        # 语法/Grammar: register_buffer 注册一个"不是可训练参数、但会随模型存盘"的张量。
        # torch.tensor 把 NumPy 统计量转成张量。
        # register_buffer stores a non-trainable tensor that is saved with the model.
        self.register_buffer("audio_mean", torch.tensor(stats["audio_mean"]))
        self.register_buffer("audio_std", torch.tensor(stats["audio_std"]))
        self.register_buffer("text_mean", torch.tensor(stats["text_mean"]))
        self.register_buffer("text_std", torch.tensor(stats["text_std"]))
        self.register_buffer("pause_mean", torch.tensor(stats["pause_mean"]))
        self.register_buffer("pause_std", torch.tensor(stats["pause_std"]))

        # 语法/Grammar: 两层 MLP = Linear + ReLU + Linear，把高维压到统一 256。
        # A two-layer MLP projects high-dimensional inputs into the common 256 space.
        self.audio_proj = nn.Sequential(
            nn.Linear(cfg["audio_dim"], project_dim),
            nn.ReLU(),
            nn.Linear(project_dim, project_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(cfg["text_dim"], project_dim),
            nn.ReLU(),
            nn.Linear(project_dim, project_dim),
        )

        # 声音、文字各用一个注意力池化
        # Audio and text each use one attention pool.
        self.audio_pool = AttentionPool(project_dim)
        self.text_pool = AttentionPool(project_dim)

        # 声音+文字融合主干
        # The audio-plus-text fusion backbone.
        self.fusion = nn.Sequential(
            nn.Linear(2 * project_dim, project_dim),
            nn.ReLU(),
            # 语法/Grammar: nn.Dropout(0.2) 训练时随机让 20% 神经元输出 0，防止死记硬背。
            # Dropout randomly zeroes 20% of neurons during training to prevent memorization.
            nn.Dropout(cfg["dropout"]),
        )

        # 停顿残差支路
        # The pause residual branch.
        self.timing = TimingResidual(
            pause_dim=3,
            hidden_dim=cfg["pause_hidden_dim"],
            out_dim=project_dim,
        )

        # 三个头，每个头只输出 1 个数字
        # Three heads; each outputs one number.
        self.fused_head = nn.Linear(project_dim, 1)
        self.audio_head = nn.Linear(project_dim, 1)
        self.text_head = nn.Linear(project_dim, 1)

    def forward(self, audio_features, text_features, pause_features, mask):
        """
        参数 / Parameters
        ----
        audio_features: [B, N, 1024]
        text_features : [B, N, 768]
        pause_features: [B, 3]
        mask          : [B, N]
        返回 dict，含主头 "fused"；启用陪练头时另有 "audio"/"text"，各是形状 [B] 的预测值。
        Returns a dict with the main head "fused"; when auxiliary heads are
        enabled it also has "audio"/"text". Each value has shape [B].
        """
        # feature-wise z-score 归一化（buffer 自动广播到每个片段）
        # Feature-wise z-score (buffers broadcast automatically to every segment).
        audio_norm = (audio_features - self.audio_mean) / self.audio_std
        text_norm = (text_features - self.text_mean) / self.text_std

        # 两层 MLP 投影，再做注意力池化
        # Two-layer MLP projection, then attention pooling.
        a = self.audio_pool(self.audio_proj(audio_norm), mask)  # [B,256]
        t = self.text_pool(self.text_proj(text_norm), mask)     # [B,256]

        # 语法/Grammar: torch.cat([a,t], dim=-1) 沿最后一维拼接，[B,256]+[B,256] -> [B,512]。
        # torch.cat concatenates along the last dimension into [B,512].
        h_base = self.fusion(torch.cat([a, t], dim=-1))  # [B,256]

        # 停顿先 z-score，再进残差小网络
        # Pauses are z-scored before entering the residual sub-network.
        pause_norm = (pause_features - self.pause_mean) / self.pause_std
        delta = self.timing(pause_norm)                  # [B,256]
        r = h_base + self.alpha * delta                  # 残差融合 / residual fusion

        # 语法/Grammar: 每个头输出 [B,1]，squeeze 变 [B]；打包成字典返回。
        # Each head gives [B,1]; squeeze makes [B]; results are returned as a dict.
        # 关掉陪练头时只返回主头 fused，训练损失也只算它。
        # With auxiliary heads off, only the fused head is returned and trained.
        out = {"fused": self.fused_head(r).squeeze(-1)}
        if self.use_aux_heads:
            out["audio"] = self.audio_head(a).squeeze(-1)
            out["text"] = self.text_head(t).squeeze(-1)
        return out
