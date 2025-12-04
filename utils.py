import argparse
import yaml
from pathlib import Path
import shutil

def flatten_dict(d, parent_key='', sep='_'):
    """將巢狀 YAML 攤平成平面 dict，例如 model: {dim: 64} → model_dim: 64"""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def auto_cast(v):
    """自動將 YAML 字串轉成 int 或 float"""
    if isinstance(v, str):
        # 嘗試轉 int
        if v.isdigit():
            return int(v)
        # 嘗試轉 float
        try:
            return float(v)
        except ValueError:
            return v
    return v


def load_yaml_to_args(yaml_path, args):
    """讀 YAML → args.xxx（並自動轉型 & 紀錄 yaml 檔名與複製）"""

    yaml_path = Path(yaml_path)

    # === Step 1: 記錄 yaml 檔名 ===
    args.yaml = yaml_path.stem 

    # === Step 2: 複製 yaml 到 ./record/{stem}/ ===
    save_dir = Path("./record") / yaml_path.stem
    save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(yaml_path, save_dir / yaml_path.name)

    # === Step 3: 開啟 YAML ===
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    flat = flatten_dict(data)

    for k, v in flat.items():
        setattr(args, k, auto_cast(v))

    return args



def get_args():
    parser = argparse.ArgumentParser()

    # 你固定會用到的參數
    parser.add_argument("-y", "--yaml", required=True, type=str,
                        help="Path to yaml config file")

    # 也可以加入一些預設 argparse 參數（可選）
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()

    # 讀取 YAML → 注入 args
    args = load_yaml_to_args(args.yaml, args)

    return args


if __name__ == "__main__":
    args = get_args()

    # ==== 測試印出所有參數 ====
    print("==== Final Args ====")
    for k, v in vars(args).items():
        print(f"{k}: {v}")

    # 之後你就能直接這樣用：
    print(args.lr)
    print(args.batch_size)
