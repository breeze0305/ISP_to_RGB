# infer.py
import argparse
import yaml
import torch
import cv2
import base64
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

from model import RawToRgbNet
from model_new import RawToRgbNet_V2

def pack_bayer(raw):
    """
    將 256x256 RGGB Bayer 轉換成 4x128x128
    raw: uint16 numpy array (H,W)
    """
    H, W = raw.shape
    H2, W2 = H // 2, W // 2

    R  = raw[0:H:2, 0:W:2]
    G1 = raw[0:H:2, 1:W:2]
    G2 = raw[1:H:2, 0:W:2]
    B  = raw[1:H:2, 1:W:2]

    out = np.stack([R, G1, G2, B], axis=0)  # (4, H/2, W/2)
    return out

def img_to_base64(img_rgb):
    """HWC(RGB uint8) → base64 string"""
    _, buffer = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return b64_str

@torch.no_grad()
def infer_one(raw_path, model, device):
    # ---- 讀 RAW ----
    raw = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
    raw = raw.astype(np.float32) / 4092

    # ---- pack4 ----
    raw = pack_bayer(raw)         # (4,128,128)
    raw = torch.from_numpy(raw).unsqueeze(0).to(device)   # (1,4,H,W)

    pred = model(raw)

    pred = pred.squeeze(0).cpu().numpy()        # (3,H,W)
    pred = np.transpose(pred, (1, 2, 0))        # HWC
    pred = (pred * 255).astype(np.uint8)
    return pred


def get_args():
    
    parser = argparse.ArgumentParser()

    parser.add_argument("--test_root", type=str, default="./src_data/val/raw",
                        help="Dataset root containing /raw (no gt)")
    parser.add_argument("--record", type=Path, required=True)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()
    return args

def main():
    args = get_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    weight = Path(args.record) / "best_ssim.pth"
    save_dir = Path(args.record) / "infer_results"
    save_dir.mkdir(parents=True, exist_ok=True)
    test_dir = Path(args.test_root) 
    with open(f"{args.record}/{args.record.stem}.yml", "r") as f:
        cfg = yaml.safe_load(f)
    
    # model = RawToRgbNet().to(device)
    model = RawToRgbNet_V2().to(device)

    model.load_state_dict(torch.load(weight, map_location=device))
    model.eval()

    # ------------------------------------------------------------
    # 取得所有 RAW 檔
    # ------------------------------------------------------------
    raw_files = sorted(list(test_dir.glob("*.png")))
    print(f"Found {len(raw_files)} RAW images")

    # ------------------------------------------------------------
    # 推論
    # ------------------------------------------------------------
    results = []
    for idx, raw_path in enumerate(tqdm(raw_files, desc="Inferencing")):
        rgb = infer_one(raw_path, model, device)

        out_path = save_dir / f"{raw_path.stem}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        b64 = img_to_base64(rgb)

        results.append({
            "id": raw_path.stem,
            "IMAGE": b64
        })

    csv_path = Path(args.record) / "final_best1.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)

    print(f"Done! All results saved to: {save_dir}")


if __name__ == "__main__":
    main()
