import torch
import torch.nn.functional as F
import piq
import numpy as np
from skimage import color

# PSNR
def compute_psnr(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt)
    if mse == 0:
        return torch.tensor(999.0)
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr


# SSIM
def compute_ssim(pred, gt):
    # 先清 NaN / Inf
    pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
    gt   = torch.nan_to_num(gt,   nan=0.0, posinf=1.0, neginf=0.0)

    # 再強制 clamp 到 SSIM 合法區間
    pred = torch.clamp(pred, 0, 1)
    gt   = torch.clamp(gt,   0, 1)

    ssim_val = piq.ssim(pred, gt, data_range=1.0)
    return ssim_val


# ΔE (CIE76)
def compute_deltaE(pred, gt):
    """
    pred, gt: torch.Tensor, shape (B,3,H,W)，數值理論上在 [0,1]
    回傳: 單一 scalar torch.Tensor（ΔE 平均值）
    遇到 NaN / Inf / shape 問題時會跳過並印出提示
    """

    # 先 detach、搬到 CPU、clamp（但 NaN/Inf clamp 不會修）
    pred = pred.detach().cpu()
    gt   = gt.detach().cpu()

    B = pred.shape[0]
    deltaEs = []

    for i in range(B):
        p = pred[i]
        g = gt[i]

        # ====== 1. 基本格式檢查 ======
        if p.shape[0] != 3 or g.shape[0] != 3:
            print(f"⚠️ [警告] 第 {i} 張圖的 channel 不是 3，跳過此樣本！ shape(p)={p.shape}, shape(g)={g.shape}")
            continue

        # ====== 2. NaN / Inf 檢查 ======
        if torch.isnan(p).any() or torch.isnan(g).any():
            print(f"🔥 [NaN 警告] 第 {i} 張 pred/gt 中出現 NaN，跳過此樣本")
            print(f"    pred range = [{p.min().item()} , {p.max().item()}]")
            print(f"    gt   range = [{g.min().item()} , {g.max().item()}]")
            continue

        if torch.isinf(p).any() or torch.isinf(g).any():
            print(f"🔥 [Inf 警告] 第 {i} 張 pred/gt 中出現 Inf，跳過此樣本")
            print(f"    pred range = [{p.min().item()} , {p.max().item()}]")
            print(f"    gt   range = [{g.min().item()} , {g.max().item()}]")
            continue

        # ====== 3. tensor → numpy，轉成 (H,W,3) ======
        p = p.permute(1,2,0).numpy().astype(np.float64)
        g = g.permute(1,2,0).numpy().astype(np.float64)

        # 再 clip 一次（避免 skimage overflow）
        p = np.clip(p, 0.0, 1.0)
        g = np.clip(g, 0.0, 1.0)

        # ====== 4. RGB → Lab（skimage 敏感，要放 try/except）======
        try:
            lab_p = color.rgb2lab(p)
            lab_g = color.rgb2lab(g)
        except Exception as e:
            print(f"❌ [skimage 轉換錯誤] 第 {i} 張 RGB → LAB 失敗，跳過此樣本：{e}")
            print(f"    p range = [{p.min()} , {p.max()}]")
            continue

        # ====== 5. ΔE 計算 ======
        de = np.sqrt(np.sum((lab_p - lab_g)**2, axis=-1))  # (H,W)
        deltaEs.append(de.mean())

    if len(deltaEs) == 0:
        print("❌ [致命警告] 所有樣本都失敗，回傳 ΔE = 0（請檢查模型是否 NaN 爆炸）")
        return torch.tensor(0.0)

    # 正常情況下回傳 mean ΔE
    return torch.tensor(deltaEs).mean()


# =====================
# Print 三者分數的函式
# =====================
def print_grades(pred, gt):
    psnr = compute_psnr(pred, gt)
    ssim = compute_ssim(pred, gt)
    deltaE = compute_deltaE(pred, gt)

    print(f"PSNR  : {psnr.item():.4f} | SSIM : {ssim.item():.4f} | ΔE : {deltaE.item():.4f}")
