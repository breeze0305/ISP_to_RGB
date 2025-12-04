# RAW-ISP Reconstruction — README

## 1. 專案介紹
本專案實作一個 RAW-to-RGB 影像還原（ISP）深度學習模型，目的為將 Bayer RAW（RGGB）資料轉換成高品質的 RGB 影像。模型採用 Encoder–Attention–Decoder 架構，並搭配 PixelShuffle 與 Refine Block，以提升細節復原能力。

訓練過程同時優化 L1、SSIM、VGG Perceptual Loss，並以 PSNR、SSIM、ΔE 三項指標進行驗證。

---

## 2. 模型架構概述
模型使用 `RawToRgbNet_V2`（見 model_new.py）。

核心設計包含：
- Encoder：多層卷積 + ResBlock 特徵提取  
- Bottleneck：雙層 Self-Attention Block（含可學習 2D 位置編碼）  
- Decoder：Upsample + Skip Connection  
- PixelShuffle Head：生成 256×256 RGB  
- Refine Block：增強局部細節，提高 SSIM 與 ΔE

---

## 3. 資料格式

```
src_data/
    train/
        raw/*.png
        gt/*.png
    val/
        raw/*.png
        gt/*.png
```

RAW 影像會先進行 RGGB → 4-channel packing（4×128×128），  
GT 則為 3-channel RGB。

---

## 4. YAML 設定（本次作業參數）

```yaml
wandb_entity: benfeng99
project_name: raw_isp
exp_name: final_best3

use_wandb: True

train_path: src_data/train
val_path: src_data/val

batch_size: 8
num_workers: 8

lr: 1e-4
max_epochs: 200
warmup_epochs: 5
min_lr: 1e-6

device: cuda
```

---

## 5. 訓練流程說明

主程式：`main.py`

訓練流程包含：

- Optimizer：AdamW  
- Learning Rate：Warmup + Cosine Decay  
- Loss：自訂 ISPLoss（L1 + SSIM + VGG）  
- 指標：PSNR / SSIM / ΔE  

模型會自動儲存：

```
best_psnr.pth
best_ssim.pth
last.pth
```

---

## 6. 執行方式

### (1) 開始訓練

```bash
python main.py -y your_config.yml
```

訓練紀錄將自動建立於：

```
record/your_config/
```

---

### (2) 推論（Inference）

```bash
python infer.py \
    --record record/your_config 
```

輸出生成於：

```
record/your_config/infer_results/
record/your_config/final_best1.csv
```

---

## 7. 評估指標（Metrics）

驗證階段會輸出：

- **PSNR**（越高越好）
- **SSIM**（越高越好）
- **ΔE（色差）**（越低越好）

---

## 8. 專案檔案結構

```
main.py               # 訓練主程式
infer.py              # 推論程式
dataset.py            # RAW/GT Dataset
model_new.py          # RawToRgbNet_V2 模型
loss.py               # ISPLoss
lr.py                 # WarmupCosine LR Scheduler
evaluation.py         # PSNR / SSIM / ΔE
utils.py              # YAML 管理
record/               # 訓練紀錄
```

---

## 9. 結論

本作業成功實現 RAW → RGB 端到端 ISP 模型，整合：

- CNN + Attention 架構  
- Perceptual-aware Loss  
- Cosine LR  
- PSNR / SSIM / ΔE 評估  

並提供可重複使用的訓練與推論流程。

---

如需英文版、簡短版或加上模型架構圖，我也可以再為你製作！
