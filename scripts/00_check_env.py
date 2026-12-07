"""步骤 0：环境自检。检查 Python 版本、关键依赖、CUDA 显卡、FFmpeg 和项目目录，
逐项打印 OK 或缺失，缺什么就去补什么。
Step 0: environment self-check. Check the Python version, key dependencies,
CUDA GPU, FFmpeg and project directories; print OK or missing item by item,
and install whatever is missing.
"""
import importlib
import shutil
import sys
from pathlib import Path

# 让脚本可以 import src：把项目根目录加进搜索路径
# Let the script import src: add the project root to the search path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402

# 需要检查的 Python 包：(import 名字, pip 名字)
# Python packages to check: (import name, pip name).
PACKAGES = [
    ("torch", "torch"),
    ("torchaudio", "torchaudio"),
    ("whisper", "openai-whisper"),
    ("transformers", "transformers"),
    ("sentencepiece", "sentencepiece"),
    ("soundfile", "soundfile"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
]


def main():
    print(f"Python 版本 / Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("  [警告] 建议使用 Python 3.10/3.11，当前版本可能不兼容")
        print("  [Warning] Python 3.10/3.11 is recommended; the current version may be incompatible")

    print("\n--- 依赖包检查 / Dependency check ---")
    missing = []
    for import_name, pip_name in PACKAGES:
        try:
            importlib.import_module(import_name)
            print(f"  [OK]   {pip_name}")
        except ImportError:
            print(f"  [缺失 / Missing] {pip_name}  ->  pip install {pip_name}")
            missing.append(pip_name)

    print("\n--- 显卡检查 / GPU check ---")
    try:
        import torch

        if torch.cuda.is_available():
            print(f"  [OK] CUDA 可用 / CUDA available，显卡 / GPU: {torch.cuda.get_device_name(0)}")
            print(f"       CUDA 版本 / CUDA version: {torch.version.cuda}")
        else:
            print("  [警告 / Warning] 没检测到 CUDA，训练会走 CPU，速度很慢")
            print("  No CUDA detected; training will run on CPU and be very slow")
    except ImportError:
        print("  [跳过 / Skip] torch 未安装 / torch is not installed")

    print("\n--- FFmpeg 检查 / FFmpeg check ---")
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        print(f"  [OK] {ffmpeg_path}")
    else:
        print("  [缺失 / Missing] 没找到 ffmpeg / ffmpeg not found")
        print("  可通过 winget 安装 / install with: winget install Gyan.FFmpeg")

    print("\n--- 项目目录检查 / Project directory check ---")
    cfg = load_config()
    for key in ("audio_dir", "transcript_dir", "feature_dir", "model_dir"):
        exists = Path(cfg[key]).exists()
        print(f"  [{'OK' if exists else '缺失 / Missing'}] {cfg[key]}")

    print("\n总结 / Summary:", "全部就绪 / All ready" if not missing else f"还有 {len(missing)} 个包没装 / {len(missing)} packages not installed: {missing}")


if __name__ == "__main__":
    main()
