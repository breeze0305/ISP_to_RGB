import cv2
import numpy as np
import torch
import albumentations as A
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path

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


class RawRGBDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)

        self.raw_dir = self.root / "raw"
        self.gt_dir  = self.root / "gt" 
        
        self.raw_files = sorted(list(self.raw_dir.glob("*.png")))

        self.gt_files = sorted(list(self.gt_dir.glob("*.png")))
        
        self.raw_max = self._scan_raw_max()

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.raw_files)

    def __getitem__(self, idx):
        raw_path = self.raw_files[idx]

        # ---- 讀 RAW ----
        raw = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        raw = raw / float(self.raw_max)

        # ---- pack 4 channel ----
        raw = pack_bayer(raw)                # (4,128,128)
        raw = torch.from_numpy(raw)          # float32 tensor

        # ---------------------------
        # train/val 讀 GT
        # ---------------------------
        gt_path = self.gt_files[idx]
        gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        gt = self.to_tensor(gt)     # (3,H,W), float32, 已 /255

        return raw, gt
    
    def _scan_raw_max(self):
        max_val = 0
        for p in self.raw_files:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            max_val = max(max_val, int(img.max()))
            
        max_val = max_val if max_val > 0 else 1
        
        with open(self.root / "raw_max.txt", "w") as f:
            f.write(str(max_val) + "\n")
        
        return max_val

if __name__ == "__main__":
    dataset = RawRGBDataset("src_data/train")
    raw, gt = dataset[0]
    print("Raw shape:", raw.shape)
    print("GT shape:", gt.shape)
    
    
    
    