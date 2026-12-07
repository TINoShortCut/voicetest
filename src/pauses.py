"""停顿特征：根据 Whisper 给的词时间，算“说话中间空白”的统计数字。
Pause features: based on the word timestamps given by Whisper, compute
statistics about the silent gaps in the middle of speech.

论文里的三个停顿特征 / The three pause features in the paper:
1. long_pause_ratio : 大于等于 1 秒的长停顿，占全部词间空白的比例
   long_pause_ratio : proportion of long pauses (>= 1 second) among all gaps
2. mean_pause       : 所有词间空白的平均时长
   mean_pause       : average duration of all between-word gaps
3. p95_pause        : 第 95 百分位停顿（排前 5% 的长停顿水平）
   p95_pause        : 95th percentile pause (the level of the top 5% long pauses)

之后还要做两步加工：先 log(1+x) 压缩大数字，再做 z-score 标准化。
Two more processing steps follow: first apply log(1+x) to compress large
numbers, then apply z-score standardization.
注意：标准化用的平均值和标准差，只能在训练集上算，不能看验证/测试集。
Note: the mean and standard deviation used for standardization must be computed
on the training set only, never on the validation or test sets.
"""
import numpy as np


def calculate_gaps(words):
    """算相邻词之间的空白时长。
    Calculate the duration of the gaps between adjacent words.

    参数 / Parameters
    ----
    words: 词列表，每个词是字典，至少包含 "start" 和 "end"（单位：秒）。
           例如 [{"start": 0.0, "end": 0.4}, {"start": 0.9, "end": 1.2}, ...]
    words: a list of words; each word is a dict containing at least "start" and
           "end" (in seconds), e.g. [{"start": 0.0, "end": 0.4}, ...].

    返回 / Returns
    ----
    np.ndarray，形状 [词数-1]，每个元素是一个空白秒数。
    np.ndarray of shape [number of words - 1]; each element is a gap in seconds.
    """
    gaps = []
    # 语法/Grammar:
    #   words[:-1] 切片=除最后一个外全部；words[1:]=除第一个外全部；
    #   zip 把两排按位置配对；for previous, current 一次解包两个变量。
    #   words[:-1] excludes the last; words[1:] excludes the first; zip pairs them;
    #   the loop unpacks two variables at once.
    for previous, current in zip(words[:-1], words[1:]):
        # 语法/Grammar: 字典取值用 ["键"]；这里 current["start"] 是后一个词的开始秒数。
        # ["key"] reads a dict value; current["start"] is the next word's start second.
        gap = current["start"] - previous["end"]
        # 语法/Grammar: max(a,b) 返回较大的数；负数 gap 被抬到 0。
        # max(a,b) returns the larger one; a negative gap is raised to 0.
        gap = max(0.0, gap)
        # 语法/Grammar: 列表.append(值) 在末尾加一个元素。
        # list.append(value) adds an element at the end.
        gaps.append(gap)
    # 语法/Grammar（NumPy）:
    #   np.array(列表, dtype=np.float32) 把 Python 列表转成 NumPy 数组；
    #   dtype 指定元素类型，float32=32 位小数，省内存、计算快。
    #   np.array converts a list to a NumPy array; dtype float32 is a 32-bit float.
    return np.array(gaps, dtype=np.float32)


def extract_pause_features(gaps):
    """把一串空白秒数，浓缩成三个统计数字。
    Condense a sequence of gap durations into three statistics.

    手算例子 / Worked example: gaps = [0, 0.5, 1.5]
      长停顿比例 / long pause ratio = 1/3 = 0.333
      平均停顿 / mean pause = (0+0.5+1.5)/3 = 0.667
      第95百分位 / 95th percentile = 1.4
    """
    # 语法/Grammar: len(数组) 返回长度；空数组时返回三个 0，避免后面算平均出错。
    # len returns the length; for an empty array return three zeros to avoid errors.
    if len(gaps) == 0:
        # 语法/Grammar: np.zeros(3) 造一个含 3 个 0 的数组。
        # np.zeros(3) builds an array of three zeros.
        return np.zeros(3, dtype=np.float32)

    # 语法/Grammar（NumPy 向量化 / vectorization）:
    #   gaps >= 1.0 不是只比一次，而是对数组"每个元素"比较，得到一排 True/False；
    #   np.mean 对这排布尔值求平均（True=1, False=0），结果就是长停顿占比。
    #   gaps >= 1.0 compares every element, giving True/False; np.mean of booleans
    #   (True=1, False=0) gives the long-pause proportion.
    long_pause_ratio = np.mean(gaps >= 1.0)
    # 语法/Grammar: np.mean(gaps) 求全部元素的平均值。
    # np.mean(gaps) averages all elements.
    mean_pause = np.mean(gaps)
    # 语法/Grammar: np.percentile(数组, 95) 取第 95 百分位数，即排在 95% 位置的值。
    # np.percentile returns the value at the 95th percentile position.
    p95_pause = np.percentile(gaps, 95)

    # 语法/Grammar: np.array([a,b,c]) 把三个数装进一个数组，形状 (3,)。
    # np.array packs three numbers into an array of shape (3,).
    return np.array(
        [long_pause_ratio, mean_pause, p95_pause],
        dtype=np.float32,
    )


def fit_pause_stats(train_features):
    """在训练集上计算标准化需要的平均值和标准差。
    Compute the mean and standard deviation needed for standardization on the
    training set.

    参数 / Parameters
    ----
    train_features: np.ndarray，形状 [训练样本数, 3]，
                    注意传入的是“已经做过 log(1+x)”的特征。
    train_features: np.ndarray of shape [number of training samples, 3]; note
                    that features passed in have already had log(1+x) applied.

    返回 / Returns
    ----
    (mean, std)：各是形状 [3] 的数组。
    (mean, std): two arrays, each of shape [3].
    """
    # 语法/Grammar: np.asarray 把输入转成数组（已经是数组就原样用，不重复拷贝）。
    # np.asarray converts input to an array without copying if it already is one.
    train_features = np.asarray(train_features, dtype=np.float32)
    # 语法/Grammar: axis=0 表示沿第 0 个轴（行方向）计算，对每一列求平均，形状 (3,)。
    # axis=0 works along the row direction, giving one mean per column, shape (3,).
    mean = train_features.mean(axis=0)
    # 语法/Grammar: .std(axis=0) 求每列标准差，衡量这一列数字波动大不大。
    # .std(axis=0) gives each column's standard deviation, measuring its spread.
    std = train_features.std(axis=0)
    # 语法/Grammar: np.maximum 逐元素取大；std 小于 1e-6 就抬到 1e-6，防止除以 0。
    # np.maximum takes the element-wise max; a tiny std is raised to 1e-6 to avoid /0.
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def log1p_pause_features(features):
    """第一步加工：log(1+x)，把特别大的停顿数字压一压。
    First processing step: log(1+x), which dampens very large pause numbers.

    比如 1 秒还是约 0.69，但 10 秒不会比 1 秒大 10 倍那么夸张。
    For example, 1 second becomes about 0.69, but 10 seconds is not a full
    10 times larger than 1 second.
    """
    features = np.asarray(features, dtype=np.float32)
    # 语法/Grammar: np.log1p(x) 计算 ln(1+x)，压缩大数字；x=0 时结果也是 0。
    # np.log1p computes ln(1+x) to dampen large numbers; it gives 0 when x=0.
    return np.log1p(features).astype(np.float32)


def transform_pause_features(features, mean, std):
    """第二步加工：z-score 标准化，让每列数字大致变成“平均 0、波动 1”。
    Second processing step: z-score standardization, which makes each column
    roughly "mean 0, spread 1".

    必须先做 log1p，再调用本函数。mean/std 来自 fit_pause_stats。
    log1p must be applied before calling this function. mean/std come from
    fit_pause_stats.
    """
    features = np.asarray(features, dtype=np.float32)
    # 语法/Grammar（广播 / broadcasting）:
    #   features 形状 (N,3)，mean/std 形状 (3,)；NumPy 自动把 mean/std 复制到每一行再相减、相除，
    #   不用手写循环。公式 (x-mean)/std 让每列大致变成"平均 0、波动 1"。
    #   The (3,) mean/std broadcast to every row automatically. (x-mean)/std makes
    #   each column roughly mean 0, spread 1.
    return ((features - mean) / std).astype(np.float32)
