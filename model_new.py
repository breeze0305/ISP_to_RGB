import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#  基礎 ResBlock（輕量 + 有效）
# ============================================================
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.PReLU(),
            nn.Conv2d(ch, ch, 3, padding=1)
        )

    def forward(self, x):
        return x + self.conv(x)


# ============================================================
#  Self-Attention Block + Learnable 2D Positional Embedding
# ============================================================
class SelfAttentionBlock(nn.Module):
    def __init__(self, in_channels, num_heads=8, expansion_factor=4, hw=32):
        super().__init__()

        self.hw = hw
        self.norm1 = nn.LayerNorm(in_channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=in_channels,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(in_channels)
        self.ffn = nn.Sequential(
            nn.Linear(in_channels, in_channels * expansion_factor),
            nn.GELU(),
            nn.Linear(in_channels * expansion_factor, in_channels)
        )

        # Learnable 2D position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, hw * hw, in_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        L = H * W

        x_flat = x.flatten(2).transpose(1, 2)  # [B, L, C]

        # interpolate pos_embed if not 32x32
        if L != self.pos_embed.shape[1]:
            pos = F.interpolate(
                self.pos_embed.reshape(1, self.hw, self.hw, -1).permute(0, 3, 1, 2),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )
            pos = pos.permute(0, 2, 3, 1).reshape(1, L, C)
        else:
            pos = self.pos_embed

        # add positional information
        x_flat = x_flat + pos

        # Attention
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_flat = x_flat + attn_out

        # FFN
        x_norm = self.norm2(x_flat)
        ffn_out = self.ffn(x_norm)
        x_flat = x_flat + ffn_out

        out = x_flat.transpose(1, 2).reshape(B, C, H, W)
        return out


# ============================================================
#  最終完整模型（強化版）
# ============================================================
class RawToRgbNet_V2(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_dim=64):
        super().__init__()

        # ---------------------------
        # Encoder
        # ---------------------------
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            nn.PReLU(),
            ResBlock(base_dim),
            ResBlock(base_dim)
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(base_dim, base_dim * 2, 3, stride=2, padding=1),
            nn.PReLU(),
            ResBlock(base_dim * 2),
            ResBlock(base_dim * 2)
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(base_dim * 2, base_dim * 4, 3, stride=2, padding=1),
            nn.PReLU(),
            ResBlock(base_dim * 4)
        )

        # ---------------------------
        # Bottleneck Attention
        # ---------------------------
        self.attn = nn.Sequential(
            SelfAttentionBlock(base_dim * 4, num_heads=8, hw=32),
            SelfAttentionBlock(base_dim * 4, num_heads=8, hw=32),
            ResBlock(base_dim * 4),
        )

        # ---------------------------
        # Decoder
        # ---------------------------
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_dim * 4, base_dim * 2, 3, padding=1),
            nn.PReLU(),
            ResBlock(base_dim * 2)
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_dim * 2 + base_dim * 2, base_dim, 3, padding=1),
            nn.PReLU(),
            ResBlock(base_dim)
        )

        # ---------------------------
        # Final PixelShuffle Head
        # ---------------------------
        self.final = nn.Sequential(
            nn.Conv2d(base_dim + base_dim, 12, 3, padding=1),
            nn.PixelShuffle(2)
        )

        # 額外細節修正（非常重要）
        self.refine = nn.Sequential(
            nn.PReLU(),
            ResBlock(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        # Bottleneck
        b = self.attn(x3)

        # Decoder
        u1 = self.up1(b)             # [B, 128, 64, 64]
        u1 = torch.cat([u1, x2], dim=1)

        u2 = self.up2(u1)            # [B, 64, 128, 128]
        u2 = torch.cat([u2, x1], dim=1)

        # PixelShuffle → 3×256×256
        out = self.final(u2)

        # refine details
        out = torch.clamp(out + self.refine(out), 0.0, 1.0)

        return out


# ============================================================
# 測試
# ============================================================
if __name__ == "__main__":
    x = torch.randn(2, 4, 128, 128).cuda()
    model = RawToRgbNet_V2().cuda()

    y = model(x)
    print("Output:", y.shape)
