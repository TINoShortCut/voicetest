"""读取 config.yaml 的小工具，避免每个文件自己拼路径。
A small helper for reading config.yaml, so every file does not need to
build paths on its own.
"""
from pathlib import Path

import yaml

# 本文件在 src/config.py，项目根目录是上两级
# This file lives at src/config.py, so the project root is two levels up.
# 语法/Grammar（pathlib 路径处理 / path handling）:
#   Path(字符串) 把文字路径包装成 Path 对象；.resolve() 补成从盘符开始的绝对路径；
#   .parents[1] 取上两级（[0] 是 src，[1] 是项目根）。
#   Path wraps a text path; resolve() makes it absolute; parents[1] goes two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path=None):
    """读取配置文件，返回字典，并补上项目根目录的绝对路径。
    Read the config file, return a dict, and add the absolute project root path.

    参数 / Parameters
    ------------------
    config_path: 可选，配置文件路径。不传就读项目根目录下的 config.yaml。
    config_path: Optional path to the config file. If omitted, config.yaml in
    the project root is read.
    """
    if config_path is None:
        # 语法/Grammar: Path 对象之间用 / 拼路径，自动适配 Windows 的 \ 和 Linux 的 /。
        # Path objects join with /, adapting to the OS separator automatically.
        config_path = PROJECT_ROOT / "config.yaml"
    config_path = Path(config_path)

    # 语法/Grammar: open(路径, 模式, encoding) 打开文件；"r"=只读，"w"=写入。
    # with 语句保证读完自动关闭；as f 把文件对象命名为 f。
    # open(path, mode, encoding); "r"=read, "w"=write. with auto-closes the file.
    with open(config_path, "r", encoding="utf-8") as f:
        # 语法/Grammar: yaml.safe_load 把 YAML 文本转成 Python 字典（安全版，不执行任意代码）。
        # yaml.safe_load parses YAML text into a Python dict (safe variant).
        cfg = yaml.safe_load(f)

    # 把相对路径统一转成绝对路径，这样从任何目录运行都不会找不到文件
    # Convert every relative path into an absolute path, so the files can be
    # found no matter which directory the program is run from.
    cfg["project_root"] = str(PROJECT_ROOT)
    # 语法/Grammar: 圆括号里用逗号隔开的一串叫"元组 tuple"，这里逐个取出键名。
    # The comma-separated values in parentheses form a tuple; keys are taken one by one.
    for key in (
        "metadata_path",
        "train_metadata_path",
        "test_metadata_path",
        "test_truth_path",
        "audio_dir",
        "transcript_dir",
        "feature_dir",
        "model_dir",
        "log_dir",
        "figure_dir",
    ):
        # 语法/Grammar: key in cfg 判断字典里有没有这个键，避免取不存在的键而报错。
        # key in cfg checks whether the dict has the key, avoiding a missing-key error.
        if key in cfg:
            cfg[key] = str(PROJECT_ROOT / cfg[key])

    return cfg
