"""损失函数：衡量模型预测和真实标签差多少。
Loss functions: measure how far the model's predictions are from the true
labels.

分类任务：三个头都用 BCEWithLogitsLoss（带 logits 的二分类交叉熵）
For the classification task: all three heads use BCEWithLogitsLoss (binary
cross-entropy with logits).
回归任务：三个头都用 MSELoss（均方误差，预测分数和真实分数的差距）
For the regression task: all three heads use MSELoss (mean squared error, the
gap between predicted and true scores).

总损失 = 0.6 * 主头损失 + 0.2 * 声音头损失 + 0.2 * 文字头损失
Total loss = 0.6 * main head loss + 0.2 * audio head loss + 0.2 * text head loss
分类和回归分开训练，绝不把两种损失混在一次训练里。
Classification and regression are trained separately; the two losses are never
mixed in a single training run.
"""
import torch.nn as nn

# 三个头的权重，加起来等于 1
# The weights of the three heads, which add up to 1.
# 语法/Grammar: 模块级变量（写在所有函数外面），导入本模块即可直接使用。
# A module-level variable defined outside functions; usable after import.
HEAD_WEIGHTS = {"fused": 0.6, "audio": 0.2, "text": 0.2}


def multi_head_loss(preds, targets, task, use_aux_heads=True):
    """计算各头的加权总损失。
    Compute the weighted total loss across the heads.

    参数 / Parameters
    ----
    preds  : model.forward 返回的 dict，值形状 [B]
    preds  : the dict returned by model.forward; values have shape [B]
    targets: 真实标签，形状 [B]。分类时是 0/1，回归时是 MMSE 分数
    targets: true labels of shape [B]. 0/1 for classification, MMSE scores for
    regression.
    task   : "classification" 或 "regression"
    task   : "classification" or "regression"
    use_aux_heads: 是否启用陪练头；false 时只算主头 fused 的损失
    use_aux_heads: whether auxiliary heads are enabled; when false, only the
    fused head's loss is computed

    返回 / Returns
    ----
    total_loss: 标量，用于反向传播
    total_loss: a scalar used for backpropagation
    parts     : dict，每个头各自的损失数值（方便打印观察）
    parts     : dict of each head's own loss value (handy for printing)
    """
    # 语法/Grammar: nn.BCEWithLogitsLoss 内部自带 sigmoid，直接吃模型原始 logit，数值更稳；
    # nn.MSELoss 计算均方误差（差值平方的平均）。
    # BCEWithLogitsLoss includes sigmoid and takes raw logits; MSELoss averages squared errors.
    if task == "classification":
        loss_fn = nn.BCEWithLogitsLoss()
    elif task == "regression":
        loss_fn = nn.MSELoss()
    else:
        # 语法/Grammar: raise 主动抛出错误并中止；f-string 把具体任务名拼进提示。
        # raise aborts with an error; the f-string inserts the offending task.
        raise ValueError(f"未知任务类型 / Unknown task type: {task}")

    # 只训主头时权重只有 fused 一项；三头时按 0.6/0.2/0.2 加权。
    # With only the main head, weight only fused; with three heads use 0.6/0.2/0.2.
    weights = HEAD_WEIGHTS if use_aux_heads else {"fused": 1.0}

    parts = {}
    total_loss = 0.0
    # 语法/Grammar: 字典.items() 同时取键和值。
    # dict.items yields both key and value.
    for head_name, weight in weights.items():
        # 语法/Grammar: 调用损失对象得到一个张量；.item() 把单元素张量转成普通数字。
        # Calling the loss object gives a tensor; item() extracts a plain number.
        head_loss = loss_fn(preds[head_name], targets)
        parts[head_name] = head_loss.item()
        total_loss = total_loss + weight * head_loss

    return total_loss, parts
