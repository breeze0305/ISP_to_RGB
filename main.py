# main.py
import torch
import wandb
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RawRGBDataset
from loss import ISPLoss
from model import RawToRgbNet
from model_new import RawToRgbNet_V2
from evaluation import print_grades, compute_psnr, compute_ssim, compute_deltaE
from lr import WarmupCosineLR
from utils import get_args

@torch.no_grad()
def validate(args, model, loader, device, epoch):
    model.eval()

    psnr_list = []
    ssim_list = []
    deltaE_list = []
    
    pbar = tqdm(loader, desc=f"validattion")

    for raw, gt in pbar:
        raw, gt = raw.to(device), gt.to(device)
        pred = model(raw)
        pred = torch.clamp(pred, 0, 1)

        # PSNR
        psnr = compute_psnr(pred, gt)
        psnr_list.append(psnr.item())
        # SSIM
        ssim = compute_ssim(pred, gt)  
        ssim_list.append(ssim.item())
        # ΔE
        deltaE = compute_deltaE(pred, gt)
        deltaE_list.append(deltaE.item())
            
    print(f"PSNR(↑)  : {np.mean(psnr_list):.4f} | "
            f"SSIM(↑) : {np.mean(ssim_list):.4f} | "
            f"ΔE(↓) : {np.mean(deltaE_list):.4f}")
    
    if args.use_wandb:
        wandb.log({
            "val/psnr(↑)": np.mean(psnr_list),
            "val/ssim(↑)": np.mean(ssim_list),
            "val/deltaE(↓)": np.mean(deltaE_list),
            "val/epoch": epoch,
        })
    
    return (
        np.mean(psnr_list),
        np.mean(ssim_list),
        np.mean(deltaE_list)
    )

def train(args, train_loader, model, optimizer, device, epoch):
    criterion = ISPLoss(device=device).to(device)
    # Epoch tqdm
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

    model.train()
    for raw, gt in pbar:
        raw, gt = raw.to(device), gt.to(device)

        pred = model(raw)
        total_loss, loss_l1, loss_ssim, loss_vgg = criterion(pred, gt)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    
        if args.use_wandb:
            wandb.log({
                "train/loss": total_loss.item(),
                "train/lr": optimizer.param_groups[0]["lr"],
                'train/loss_l1': loss_l1.item(),
                'train/loss_ssim': loss_ssim.item(),
                'train/loss_vgg': loss_vgg.item(),
                'train/epoch': epoch,
            })
    
    
def main():
    args = get_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    record_path = Path("./record") / args.yaml

    if args.use_wandb:
        wandb.init(entity=args.wandb_entity,
                   project=args.project_name,
                   name=args.exp_name,
                   config=args)
    
    # model = RawToRgbNet().to(device)
    model = RawToRgbNet_V2().to(device)
        
    train_set = RawRGBDataset(args.train_path)
    val_set   = RawRGBDataset(args.val_path)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False)
    
    # print dateset len
    print(f"Train set size: {len(train_set)}")
    print(f"Val set size  : {len(val_set)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = WarmupCosineLR(
        optimizer,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
        min_lr=args.min_lr  # 建議最終 LR
    )

    # ---------------------------
    # Best score
    # ---------------------------
    best_psnr = -1  # 越大越好（PSNR 或 綜合分數）
    besr_ssim = -1
    for epoch in range(args.max_epochs):
        train(args, train_loader, model, optimizer, device, epoch)
        val_psnr, val_ssim, val_deltae = validate(args, model, val_loader, device, epoch)
        scheduler.step()
        # ---------------------------
        # Save BEST
        # ---------------------------
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), record_path / "best_psnr.pth")
            print(f">>> Saved BEST model | score(↑) = {best_psnr:.4f}")
            
        if val_ssim > besr_ssim:
            besr_ssim = val_ssim
            torch.save(model.state_dict(), record_path / "best_ssim.pth")
            print(f">>> Saved BEST SSIM model | score(↑) = {besr_ssim:.4f}")

        # ---------------------------
        # Save LAST
        # ---------------------------
        torch.save(model.state_dict(), record_path / "last.pth")


if __name__ == "__main__":
    main()
