import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, emb_dim, timesteps):
        super().__init__()
        self.emb_dim = emb_dim

        # 这里的 seq_len 替换成了扩散模型的最大时间步 (例如 1000)
        t_emb_table = torch.zeros(timesteps, emb_dim)

        position = torch.arange(0, timesteps, dtype=torch.float).unsqueeze(1)
        div_term = torch.pow(10000.0, -torch.arange(0, emb_dim, 2, dtype=torch.float) / emb_dim)

        t_emb_table[:, 0::2] = torch.sin(position * div_term)
        t_emb_table[:, 1::2] = torch.cos(position * div_term)

        # (timesteps, emb_dim)
        self.register_buffer('t_emb_table', t_emb_table)

    def forward(self, t):
        """
        输入 t 的形状: (Batch_Size,)
        输出形状: (Batch_Size, emb_dim)
        """
        # 将传入的时间步 t 作为索引，直接从提前建好的 pe 表中把对应的向量抽出来
        t_emb = self.t_emb_table[t]
        return t_emb


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )

        # 将时间特征映射到与输出通道数一致
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

        # 匹配输入输出通道维度，用于残差相加
        self.shortcut = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)

        # 注入时间步：将 (Batch, Channels) 转换为 (Batch, Channels, 1, 1) 利用广播机制相加
        time_emb = self.time_mlp(t_emb).view(-1, h.shape[1], 1, 1)
        h = h + time_emb

        h = self.conv2(h)
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        # batch_first=True 允许输入形状为 (Batch, Seq_Len, Embed_Dim)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        # Pre-LN 归一化
        h = self.norm(x)

        # 将图像特征图展平为序列: (Batch, Channels, H*W) -> (Batch, H*W, Channels)
        h = h.view(B, C, H * W).permute(0, 2, 1)

        # 自注意力计算 (Query, Key, Value 都是 h 本身)
        attn_out, _ = self.attn(h, h, h)

        # 还原回图像形状: (Batch, H*W, Channels) -> (Batch, Channels, H, W)
        attn_out = attn_out.permute(0, 2, 1).view(B, C, H, W)

        # 残差连接
        return x + attn_out
