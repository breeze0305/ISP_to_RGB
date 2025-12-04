import math
from torch.optim.lr_scheduler import _LRScheduler

class WarmupCosineLR(_LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_epochs,
        max_epochs,
        min_lr=0,
        last_epoch=-1
    ):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # 訓練一開始 → Warmup
        if self.last_epoch < self.warmup_epochs:
            warmup_ratio = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * warmup_ratio for base_lr in self.base_lrs]

        # Warmup 結束 → Cosine 衰減
        cosine_epoch = self.last_epoch - self.warmup_epochs
        cosine_total = self.max_epochs - self.warmup_epochs

        return [
            self.min_lr + (base_lr - self.min_lr) * 
            0.5 * (1 + math.cos(math.pi * cosine_epoch / cosine_total))
            for base_lr in self.base_lrs
        ]
