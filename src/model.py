import torch
import torch.nn as nn
from utils.blocks import TimeEmbedding, ResBlock, AttentionBlock
import config

class AnimeUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=config.BASE_CHANNELS):
        super().__init__()
        t_emb_dim = base_channels * 4

        self.global_time_mlp = nn.Sequential(
            TimeEmbedding(emb_dim=base_channels, timesteps=config.TIMESTEPS),
            nn.Linear(base_channels, t_emb_dim),
            nn.SiLU(),
            nn.Linear(t_emb_dim, t_emb_dim)
        )

        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1)

        # --- Down 1: 64x64 -> 32x32 ---
        self.down1_1 = ResBlock(base_channels, base_channels, t_emb_dim)
        self.down1_2 = ResBlock(base_channels, base_channels, t_emb_dim)
        self.down1_3 = nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)

        # --- Down 2: 32x32 -> 16x16 ---
        self.down2_1 = ResBlock(base_channels, base_channels * 2, t_emb_dim)
        self.down2_attn1 = AttentionBlock(base_channels * 2)
        self.down2_2 = ResBlock(base_channels * 2, base_channels * 2, t_emb_dim)
        self.down2_attn2 = AttentionBlock(base_channels * 2)
        self.down2_3 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)

        # --- Down 3: 16x16 -> 8x8 ---
        self.down3_1 = ResBlock(base_channels * 2, base_channels * 2, t_emb_dim)
        self.down3_attn1 = AttentionBlock(base_channels * 2)
        self.down3_2 = ResBlock(base_channels * 2, base_channels * 2, t_emb_dim)
        self.down3_attn2 = AttentionBlock(base_channels * 2)
        self.down3_3 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)

        # --- Middle: 8x8 ---
        self.mid1 = ResBlock(base_channels * 2, base_channels * 2, t_emb_dim)
        self.mid_attn = AttentionBlock(base_channels * 2)
        self.mid2 = ResBlock(base_channels * 2, base_channels * 2, t_emb_dim)

        # --- Up 1: 8x8 -> 16x16 ---
        self.up1_up = nn.ConvTranspose2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up1_1 = ResBlock(base_channels * 4, base_channels * 2, t_emb_dim)
        self.up1_attn1 = AttentionBlock(base_channels * 2)
        self.up1_2 = ResBlock(base_channels * 4, base_channels * 2, t_emb_dim)
        self.up1_attn2 = AttentionBlock(base_channels * 2)

        # --- Up 2: 16x16 -> 32x32 ---
        self.up2_up = nn.ConvTranspose2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up2_1 = ResBlock(base_channels * 4, base_channels, t_emb_dim)
        self.up2_attn1 = AttentionBlock(base_channels)
        self.up2_2 = ResBlock(base_channels * 3, base_channels, t_emb_dim)
        self.up2_attn2 = AttentionBlock(base_channels)

        # --- Up 3: 32x32 -> 64x64 ---
        self.up3_up = nn.ConvTranspose2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)
        self.up3_1 = ResBlock(base_channels * 2, base_channels, t_emb_dim)
        self.up3_2 = ResBlock(base_channels * 2, base_channels, t_emb_dim)

        # --- Output Conv ---
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        t_emb = self.global_time_mlp(t)  # (batch, t_emb_dim)

        x = self.init_conv(x)  # (batch, base_channels, 64, 64)

        skips = []

        # Down
        x = self.down1_1(x, t_emb)  # (batch, base_channels, 64, 64)
        skips.append(x)
        x = self.down1_2(x, t_emb)  # (batch, base_channels, 64, 64)
        skips.append(x)
        x = self.down1_3(x)  # (batch, base_channels, 32, 32)

        x = self.down2_1(x, t_emb)  # (batch, base_channels * 2, 32, 32)
        x = self.down2_attn1(x)  # (batch, base_channels * 2, 32, 32)
        skips.append(x)
        x = self.down2_2(x, t_emb)  # (batch, base_channels * 2, 32, 32)
        x = self.down2_attn2(x)  # (batch, base_channels * 2, 32, 32)
        skips.append(x)
        x = self.down2_3(x)  # (batch, base_channels * 2, 16, 16)

        x = self.down3_1(x, t_emb)  # (batch, base_channels * 2, 16, 16)
        x = self.down3_attn1(x)  # (batch, base_channels * 2, 16, 16)
        skips.append(x)
        x = self.down3_2(x, t_emb)  # (batch, base_channels * 2, 16, 16)
        x = self.down3_attn2(x)  # (batch, base_channels * 2, 16, 16)
        skips.append(x)
        x = self.down3_3(x)  # (batch, base_channels * 2, 8, 8)

        # Middle
        x = self.mid1(x, t_emb)  # (batch, base_channels * 2, 8, 8)
        x = self.mid_attn(x)  # (batch, base_channels * 2, 8, 8)
        x = self.mid2(x, t_emb)  # (batch, base_channels * 2, 8, 8)

        # Up
        x = self.up1_up(x)  # (batch, base_channels * 2, 16, 16)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 4, 16, 16)
        x = self.up1_1(x, t_emb)  # (batch, base_channels * 2, 16, 16)
        x = self.up1_attn1(x)  # (batch, base_channels * 2, 16, 16)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 4, 16, 16)
        x = self.up1_2(x, t_emb)  # (batch, base_channels * 2, 16, 16)
        x = self.up1_attn2(x)  # (batch, base_channels * 2, 16, 16)

        x = self.up2_up(x)  # (batch, base_channels * 2, 32, 32)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 4, 32, 32)
        x = self.up2_1(x, t_emb)  # (batch, base_channels, 32, 32)
        x = self.up2_attn1(x)  # (batch, base_channels, 32, 32)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 3, 32, 32)
        x = self.up2_2(x, t_emb)  # (batch, base_channels, 32, 32)
        x = self.up2_attn2(x)  # (batch, base_channels, 32, 32)

        x = self.up3_up(x)  # (batch, base_channels, 64, 64)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 2, 64, 64)
        x = self.up3_1(x, t_emb)  # (batch, base_channels, 64, 64)
        x = torch.cat([x, skips.pop()], dim=1)  # (batch, base_channels * 2, 64, 64)
        x = self.up3_2(x, t_emb)  # (batch, base_channels, 64, 64)

        return self.out(x)  # (batch, out_channels, 64, 64)