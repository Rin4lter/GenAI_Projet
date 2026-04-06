import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, emb_dim, timesteps):
        super().__init__()
        self.emb_dim = emb_dim

        t_emb_table = torch.zeros(timesteps, emb_dim)

        position = torch.arange(0, timesteps, dtype=torch.float).unsqueeze(1)
        div_term = torch.pow(10000.0, -torch.arange(0, emb_dim, 2, dtype=torch.float) / emb_dim)

        t_emb_table[:, 0::2] = torch.sin(position * div_term)
        t_emb_table[:, 1::2] = torch.cos(position * div_term)

        # (timesteps, emb_dim)
        self.register_buffer('t_emb_table', t_emb_table)

    def forward(self, t):
        """
        t : (Batch_Size,)
        t_emb : (Batch_Size, emb_dim)
        """
        # Use timestep t as an index to retrieve the corresponding vector from the pre-built t_emb_table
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

        # Map time features to match the number of output channels
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

        # Adjust channels to match for residual sum
        self.shortcut = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)

        # Reshape time embedding to (B, C, 1, 1) for broadcasting
        time_emb = self.time_mlp(t_emb).view(-1, h.shape[1], 1, 1)
        h = h + time_emb

        h = self.conv2(h)
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        # Set batch_first=True to allow input shape (Batch, Seq_Len, Embed_Dim)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)

        # (Batch, Channels, H*W) -> (Batch, H*W, Channels)
        h = h.view(B, C, H * W).permute(0, 2, 1)

        # Self-attention on h (where Q = K = V = h)
        attn_out, _ = self.attn(h, h, h)

        # (Batch, H*W, Channels) -> (Batch, Channels, H, W)
        attn_out = attn_out.permute(0, 2, 1).view(B, C, H, W)

        # residual sum
        return x + attn_out
