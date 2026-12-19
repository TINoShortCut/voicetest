"""声音特征：用【Whisper-medium 自己的 encoder】把每个声音片段变成 1024 个数字。
Audio features: use Whisper-medium's own encoder to turn each audio segment
into 1024 numbers.

论文做法（见论文 III.A 与 Fig. 1）/ Paper method (see paper III.A and Fig. 1):
  同一个 Whisper-medium 模型既负责转写，又负责提供声音 embedding。
  The same Whisper-medium model both transcribes and provides audio embeddings.
  整段录音过一次 encoder，得到按时间排列的帧向量（每帧 0.02 秒，medium 为 1024 维），
  再按每个片段的起止时间，把落在该片段里的帧向量取平均，得到片段级 1024 维向量。
  The whole recording passes through the encoder once, producing time-ordered
  frame vectors (one frame every 0.02 s; 1024-dim for medium). For each segment,
  the frame vectors falling inside its start/end times are averaged, giving a
  1024-dimensional segment vector.

注意 / Note:
  Whisper 单个窗口是 30 秒。这里用滑动窗口把整段录音按 30 秒切块、逐块过 encoder，
  再把帧向量沿时间拼接，因此超过 30 秒的录音也能完整覆盖，不再截断尾部。
  A Whisper window is 30 s. We slide the window across the whole recording,
  encode each 30-second block and concatenate the frames, so recordings longer
  than 30 s are fully covered with no trimmed tail.
"""
import numpy as np
import torch


def load_audio(audio_path, sample_rate=16000):
    """读取音频并统一成 16000Hz 单声道，返回一维 numpy 数组。
    Read the audio as 16000Hz mono; return a 1-D numpy array.
    """
    import whisper

    # 语法/Grammar: whisper.load_audio 固定按 16000Hz 读取，返回 NumPy 一维数组。
    # whisper.load_audio reads at 16000Hz, returning a 1-D NumPy array.
    audio = whisper.load_audio(str(audio_path))
    # 语法/Grammar: .astype(np.float32) 复制并转换数组元素类型为 32 位小数。
    # .astype returns a copy converted to 32-bit float.
    return audio.astype(np.float32)


def extract_whisper_embeddings(whisper_model, audio, segments, device):
    """整段录音过 Whisper encoder，再按片段平均帧向量。
    Pass the whole recording through the Whisper encoder, then average the
    frame vectors within each segment.

    参数 / Parameters
    ----
    whisper_model : load_whisper_model 返回的 Whisper 模型
    whisper_model : the Whisper model returned by load_whisper_model
    audio         : 一维 numpy 波形（16000Hz）
    audio         : 1-D numpy waveform (16000Hz)
    segments      : Whisper 片段列表，每个含 start/end（秒）
    segments      : list of Whisper segments, each with start/end (seconds)
    device        : "cuda" 或 "cpu"
    device        : "cuda" or "cpu"

    返回 / Returns
    ----
    np.ndarray，形状 [N, 1024]，N 等于片段数。
    np.ndarray of shape [N, 1024], where N equals the number of segments.
    """
    import whisper

    # encoder 输出的每个 token 对应多少秒：每个 token 跨 320 个采样点 / 每秒 16000 点 = 0.02 秒
    # Seconds per encoder output token: 320 samples per token / 16000 samples per second = 0.02 s.
    # 注意：梅尔谱是每帧 0.01 秒（30 秒 3000 帧），encoder 两次卷积下采样后，输出每个 token 0.02 秒（1500 个）；
    # 下面要编号的是 encoder token，所以必须用 0.02，不能用梅尔帧的 0.01。
    # Note: mel frames are 0.01 s each; after the encoder's two strided conv layers each
    # token is 0.02 s (1500 tokens). The indices below address encoder tokens, so use 0.02.
    # 直接写死 0.02 秒（320 采样点 / 16000Hz），比 getattr 兜底更简单易懂。
    # Hardcode 0.02 s (320 samples / 16000 Hz) directly; simpler than getattr fallbacks.
    time_per_token = 0.02

    # 滑动窗口 / Sliding window：每次取 30 秒过 encoder，逐块编码再拼接，支持长音频。
    # Encode 30-second chunks in a loop and concatenate them, so recordings longer
    # than 30 s are fully covered instead of being trimmed.
    # 新版 whisper（20250625 起）把这些常量放在 whisper.audio 子模块下，
    # 顶层不再有 whisper.N_SAMPLES，所以这里显式导入 whisper.audio 再取值。
    # Newer whisper puts these constants under the whisper.audio submodule and no
    # longer exposes whisper.N_SAMPLES at the top level, so import it explicitly.
    import whisper.audio

    window_samples = whisper.audio.N_SAMPLES              # 480000 个采样点 = 30 秒 / 480000 = 30 s
    samples_per_token = whisper.audio.N_SAMPLES_PER_TOKEN # 320 个采样点 = 每个 token 0.02 秒 / 320 = 0.02 s per token
    total_samples = audio.shape[0]
    chunks = []
    seek = 0
    while seek < total_samples:
        # 语法/Grammar: audio[seek:] 从当前位置开始；pad_or_trim 自动把最后不足 30 秒的块补零。
        # audio[seek:] starts here; pad_or_trim zero-pads the final short block.
        block = whisper.pad_or_trim(audio[seek:])
        # 语法/Grammar: log_mel_spectrogram 把波形转成对数梅尔谱 [80, 3000]；.to(device) 搬上显卡。
        # log_mel_spectrogram turns the block into a log-mel spectrogram; to moves it to the device.
        mel = whisper.log_mel_spectrogram(block).to(device)
        # 语法/Grammar（PyTorch）: no_grad 关闭梯度记录省显存；unsqueeze 加批次维；encoder 输出 [1,1500,1024]，squeeze 回到 [1500,1024]。
        # no_grad saves memory; unsqueeze adds a batch dim; the encoder gives [1,1500,1024], squeeze removes the batch dim.
        with torch.no_grad():
            frames = whisper_model.encoder(mel.unsqueeze(0)).squeeze(0)
        chunks.append(frames)
        seek += window_samples

    # 所有窗口沿时间拼接 / Concatenate all chunks along the time axis.
    frame_vectors = torch.cat(chunks, dim=0)
    # 去掉最后窗口因补零产生的尾部假帧，只保留真实时长对应的 token。
    # Drop the zero-padded tail frames of the last block, keeping only real-duration tokens.
    real_frames = int(np.ceil(total_samples / samples_per_token))
    frame_vectors = frame_vectors[:real_frames]
    # frame_vectors: [帧数 frames, 1024]，覆盖整段录音；每个 token 0.02 秒。
    # frame_vectors: [frames, 1024] covering the whole recording; 0.02 s per token.

    n_frames = frame_vectors.shape[0]
    rows = []
    for seg in segments:
        # 语法/Grammar: int(round(...)) 先四舍五入再转整数，索引必须是整数。
        # round then int gives an integer index; indices cannot be fractional.
        start_frame = int(round(seg["start"] / time_per_token))
        end_frame = int(round(seg["end"] / time_per_token))
        # 语法/Grammar: max/min 嵌套用来把编号夹在 [0, n_frames] 合法区间。
        # Nested max/min clamp the index into the valid range.
        start_frame = max(0, min(start_frame, n_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, n_frames))

        # 语法/Grammar: 切片 [start:end] 取若干帧；.mean(dim=0) 沿帧方向平均成一条 1024 向量。
        # Slice takes frames; mean(dim=0) averages them into one 1024-vector.
        segment_vector = frame_vectors[start_frame:end_frame].mean(dim=0)
        rows.append(segment_vector)

    if len(rows) == 0:
        # 语法/Grammar: np.zeros((0,1024)) 造一个 0 行 1024 列的空表。
        # np.zeros((0,1024)) builds an empty table with 0 rows and 1024 columns.
        return np.zeros((0, frame_vectors.shape[1]), dtype=np.float32)

    # 语法/Grammar: torch.stack(列表) 把多个同形状张量叠成一个；.cpu() 搬回内存，.numpy() 转 NumPy。
    # torch.stack joins tensors; cpu moves back to memory; numpy converts to NumPy.
    return torch.stack(rows, dim=0).cpu().numpy().astype(np.float32)
