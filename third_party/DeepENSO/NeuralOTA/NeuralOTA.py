import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.5):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=16, num_channels=out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=16, num_channels=out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )

    def forward(self, x):
        return self.conv(x)


class KQVAttention(nn.Module):
    def __init__(self, in_channels, heads=32, dropout=0.5):
        super().__init__()
        self.heads = heads
        self.scale = (in_channels // heads) ** -0.5
        self.qkv = nn.Conv2d(in_channels, in_channels * 3, 1)
        self.proj = nn.Conv2d(in_channels, in_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1)
        out = out.reshape(B, C, H, W)
        return self.proj(out) + x


class NeuralOTA(nn.Module):
    def __init__(self, in_channels=21, out_channels=512):
        super(NeuralOTA, self).__init__()
        # Increase widths to boost total parameters ~150M
        self.encoder1 = DoubleConv(in_channels, 512)
        self.pool1 = nn.MaxPool2d(2, ceil_mode=True)
        self.encoder2 = DoubleConv(512, 1024)
        self.pool2 = nn.MaxPool2d(2, ceil_mode=True)
        self.encoder3 = DoubleConv(1024, 2048)
        self.pool3 = nn.MaxPool2d(2, ceil_mode=True)
        self.encoder4 = DoubleConv(2048, 2048)

        self.attn = KQVAttention(2048, heads=32)

        self.up0 = nn.ConvTranspose2d(2048, 2048, kernel_size=2, stride=2)
        self.decoder0 = DoubleConv(2048 + 2048, 2048)
        self.up1 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(1024 + 1024, 1024)
        self.up2 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(512 + 512, 512)

        # Increase final conv parameters
        self.final_conv = nn.Conv2d(512, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        attn = self.attn(enc4)

        up0 = self.up0(attn)
        dec0 = self.decoder0(torch.cat([up0, enc3], dim=1))
        up1 = self.up1(dec0)
        dec1 = self.decoder1(torch.cat([up1, enc2], dim=1))
        up2 = self.up2(dec1)
        dec2 = self.decoder2(torch.cat([up2, enc1], dim=1))

        out = self.final_conv(dec2)
        return out