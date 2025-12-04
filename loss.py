import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights, vgg19, VGG19_Weights
import piq

# ============================================================
#  安全 clamp：處理 NaN / +/-Inf，避免傳到 SSIM/VGG 時爆炸
# ============================================================
def safe_clamp(x, min_val=0.0, max_val=1.0):
    min_t = torch.tensor(min_val, device=x.device)
    max_t = torch.tensor(max_val, device=x.device)
    x = torch.nan_to_num(x, nan=min_t, posinf=max_t, neginf=min_t)
    return torch.clamp(x, min=min_t.item(), max=max_t.item())


class ISPLoss(nn.Module):
    """
    Final Loss = w_l1 * L1 + w_ssim * SSIM + w_vgg * VGG
    Default:
        L1   = 1.0
        SSIM = 0.2
        VGG  = 0.05
    """

    def __init__(self, w_l1=1.0, w_ssim=0.3, w_vgg=0.1, device=None):
        super().__init__()

        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_vgg = w_vgg

        # ---- SSIM ----
        self.ssim_loss = piq.SSIMLoss(data_range=1.0)

        # ---- VGG ----
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg.eval()

        # ---- ImageNet mean/std ----
        self.register_buffer("vgg_mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("vgg_std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

        # ---- move to device ----
        if device is not None:
            self.to(device)
            self.vgg.to(device)
            self.ssim_loss.to(device)

    # ------------------------------------------------------------
    #  VGG perceptual loss
    # ------------------------------------------------------------
    def vgg_loss(self, pred, gt):
        mean = self.vgg_mean.to(pred.device)
        std  = self.vgg_std.to(pred.device)

        pred_n = (pred - mean) / std
        gt_n   = (gt   - mean) / std

        pred_feat = self.vgg(pred_n)
        gt_feat   = self.vgg(gt_n)

        return F.l1_loss(pred_feat, gt_feat)

    # ------------------------------------------------------------
    #  Forward
    # ------------------------------------------------------------
    def forward(self, pred, gt):
        """
        pred, gt: (B,3,H,W), RGB ideally in [0,1]
        """

        # ---- safe clamp to avoid NaN/Inf inside SSIM/VGG ----
        pred_clamped = safe_clamp(pred)
        gt_clamped   = safe_clamp(gt)

        # ---- 1) L1 ----
        loss_l1 = F.l1_loss(pred_clamped, gt_clamped)

        # ---- 2) SSIM ----
        loss_ssim = self.ssim_loss(pred_clamped, gt_clamped)

        # ---- 3) VGG ----
        loss_vgg = self.vgg_loss(pred_clamped, gt_clamped)

        # ---- weighted sum ----
        total_loss = (
            self.w_l1   * loss_l1 +
            self.w_ssim * loss_ssim +
            self.w_vgg  * loss_vgg
        )

        return total_loss, loss_l1, loss_ssim, loss_vgg


