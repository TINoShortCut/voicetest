"""文字特征：用 XLM-RoBERTa 把每个文字片段变成 768 个数字。
Text features: use XLM-RoBERTa to turn each text segment into 768 numbers.

做法：把一个片段里所有词的向量取平均（mean pooling），
得到这个片段的 768 维表示。XLM-R 同时支持中文和英文。
Method: average the vectors of all words in a segment (mean pooling) to get
its 768-dimensional representation. XLM-R supports both Chinese and English.
XLM-R 也只当“编码器”，参数不训练。
XLM-R also only acts as an "encoder"; its parameters are not trained.
"""
import numpy as np
import torch


def load_text_encoder(model_name="xlm-roberta-base", device="cuda"):
    """加载分词器和 XLM-R 模型。第一次运行会自动下载。
    Load the tokenizer and the XLM-R model. They are downloaded automatically
    on the first run.
    """
    from transformers import AutoModel, AutoTokenizer

    # 语法/Grammar: AutoTokenizer/AutoModel 按模型名自动匹配对应的分词器和模型。
    # Auto* automatically picks the right tokenizer/model for the given name.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    # 语法/Grammar: .to(device) 搬上显卡；.eval() 切推理模式，关掉 dropout。
    # to moves the model; eval switches to inference and turns off dropout.
    model.to(device)
    model.eval()  # 推理模式：关掉 dropout，不更新参数
    # Inference mode: turn off dropout and do not update parameters.
    return tokenizer, model


def extract_segment_text_embedding(text, tokenizer, model, device):
    """一个文字片段 -> 一个 768 维向量。
    One text segment -> one 768-dimensional vector.
    """
    # 语法/Grammar: 分词器把文字切成 token 并转成数字编号；
    # return_tensors="pt" 返回 PyTorch 张量；truncation/max_length 超长截断；padding 补齐。
    # The tokenizer splits text into numbered tokens; "pt" gives PyTorch tensors;
    # truncation caps length; padding aligns short inputs.
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    # 语法/Grammar（字典推导式 / dict comprehension）:
    #   {k: v.to(device) for k, v in inputs.items()} 对每个键值对生成新字典，把张量搬上显卡。
    #   This builds a new dict, moving every tensor to the device.
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 语法/Grammar: **inputs 是"字典拆包"，把字典里的键值对自动变成命名参数传进模型。
    # **inputs unpacks the dict into named arguments for the model.
    with torch.no_grad():
        outputs = model(**inputs)

    # 最后一层每个词的向量 [1, 词数, 768]
    # Per-word vectors from the last layer [1, number of words, 768].
    token_vectors = outputs.last_hidden_state
    # 语法/Grammar: attention_mask 里真实词=1、补齐=0；.unsqueeze(-1) 在末尾加一维 [1,词数,1]。
    # attention_mask marks real words; unsqueeze(-1) adds a trailing dimension.
    attention_mask = inputs["attention_mask"].unsqueeze(-1)  # [1, 词数, 1] / [1, words, 1]

    # 语法/Grammar（广播 / broadcasting）: 相乘后补齐位置的词向量变 0；.sum(dim=1) 沿词轴求和。
    # Multiplication zeroes padded vectors; sum(dim=1) adds along the word axis.
    summed = (token_vectors * attention_mask).sum(dim=1)
    # 语法/Grammar: .clamp(min=1e-6) 把值限制在不小于 1e-6，防止除以 0。
    # clamp enforces a minimum value to avoid division by zero.
    counts = attention_mask.sum(dim=1).clamp(min=1e-6)
    mean_vector = summed / counts  # [1, 768]
    # 语法/Grammar: squeeze 去掉批次维，cpu 搬回内存，numpy 转 NumPy 数组。
    # squeeze removes the batch dim; cpu/numpy return a NumPy array.
    return mean_vector.squeeze(0).cpu().numpy().astype(np.float32)


def extract_text_features(segments, tokenizer, model, device):
    """把一段录音的所有文字片段批量编码。
    Encode all text segments of one recording in a batch.

    参数 / Parameters
    ----
    segments: 字符串列表，例如 ["男孩在拿饼干", "水快流出来了", "妈妈没有注意"]
    segments: a list of strings, e.g. ["男孩在拿饼干", "水快流出来了", "妈妈没有注意"]

    返回 np.ndarray，形状 [N, 768]，N 是片段数。
    Returns np.ndarray of shape [N, 768], where N is the number of segments.
    """
    # 语法/Grammar: 没有片段时返回 0 行 768 列的空表，保持形状约定一致。
    # With no segments, return an empty 0-by-768 table to keep the shape contract.
    if len(segments) == 0:
        return np.zeros((0, 768), dtype=np.float32)

    # 语法/Grammar（列表推导式 / list comprehension）: 对每个文字调用编码函数，收集成列表。
    # The comprehension calls the encoder on every text and collects the vectors.
    rows = [
        extract_segment_text_embedding(text, tokenizer, model, device)
        for text in segments
    ]
    # 语法/Grammar: np.stack 沿 axis=0 把多个 [768] 叠成 [N,768]。
    # np.stack joins multiple [768] vectors into [N,768].
    return np.stack(rows, axis=0)
