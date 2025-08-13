import torch
import torch.nn as nn
import torch.nn.functional as F

class WNet1D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(0.01)
        
        # First U-Net
        # Encoder
        self.enc1_1 = self._conv_block(in_channels, 64)
        self.enc1_2 = self._conv_block(64, 128)
        self.enc1_3 = self._conv_block(128, 256)
        self.enc1_4 = self._conv_block(256, 512)
        
        # Center
        self.center1 = self._conv_block(512, 1024)
        
        # Decoder with proper channel handling for skip connections
        self.upconv1_4 = self._upconv_block(1024, 512)
        self.dec1_4 = self._conv_block(1024, 512)  # 512 (up) + 512 (skip)
        
        self.upconv1_3 = self._upconv_block(512, 256)
        self.dec1_3 = self._conv_block(512, 256)  # 256 (up) + 256 (skip)
        
        self.upconv1_2 = self._upconv_block(256, 128)
        self.dec1_2 = self._conv_block(256, 128)  # 128 (up) + 128 (skip)
        
        self.upconv1_1 = self._upconv_block(128, 64)
        self.dec1_1 = self._conv_block(128, 64)  # 64 (up) + 64 (skip)
        
        self.final1 = nn.Conv1d(64, out_channels, kernel_size=1)
        
        # Second U-Net (same structure)
        self.enc2_1 = self._conv_block(out_channels, 64)
        self.enc2_2 = self._conv_block(64, 128)
        self.enc2_3 = self._conv_block(128, 256)
        self.enc2_4 = self._conv_block(256, 512)
        
        self.center2 = self._conv_block(512, 1024)
        
        self.upconv2_4 = self._upconv_block(1024, 512)
        self.dec2_4 = self._conv_block(1024, 512)
        
        self.upconv2_3 = self._upconv_block(512, 256)
        self.dec2_3 = self._conv_block(512, 256)
        
        self.upconv2_2 = self._upconv_block(256, 128)
        self.dec2_2 = self._conv_block(256, 128)
        
        self.upconv2_1 = self._upconv_block(128, 64)
        self.dec2_1 = self._conv_block(128, 64)
        
        self.final2 = nn.Conv1d(64, out_channels, kernel_size=1)
        
        # Pooling and upsampling
        self.pool = nn.MaxPool1d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
            self.leaky_relu,
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
            self.leaky_relu
        )
    
    def _upconv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
            self.leaky_relu
        )
    
    def forward(self, x):
        # Input shape: [batch, length, channels] -> [batch, channels, length]
        if x.dim() == 3 and x.shape[1] != 1:
            x = x.permute(0, 2, 1)
        
        # First U-Net pass
        # Encoder
        e1 = self.enc1_1(x)  # [20, 64, 1024]
        p1 = self.pool(e1)    # [20, 64, 512]
        
        e2 = self.enc1_2(p1)  # [20, 128, 512]
        p2 = self.pool(e2)    # [20, 128, 256]
        
        e3 = self.enc1_3(p2)  # [20, 256, 256]
        p3 = self.pool(e3)    # [20, 256, 128]
        
        e4 = self.enc1_4(p3)  # [20, 512, 128]
        p4 = self.pool(e4)    # [20, 512, 64]
        
        # Center
        c1 = self.center1(p4)  # [20, 1024, 64]
        
        # Decoder with skip connections
        u4 = self.upsample(c1)  # [20, 1024, 128]
        u4 = self.upconv1_4(u4)  # [20, 512, 128]
        d4 = self.dec1_4(torch.cat([u4, e4], dim=1))  # [20, 512, 128]
        
        u3 = self.upsample(d4)  # [20, 512, 256]
        u3 = self.upconv1_3(u3)  # [20, 256, 256]
        d3 = self.dec1_3(torch.cat([u3, e3], dim=1))  # [20, 256, 256]
        
        u2 = self.upsample(d3)  # [20, 256, 512]
        u2 = self.upconv1_2(u2)  # [20, 128, 512]
        d2 = self.dec1_2(torch.cat([u2, e2], dim=1))  # [20, 128, 512]
        
        u1 = self.upsample(d2)  # [20, 128, 1024]
        u1 = self.upconv1_1(u1)  # [20, 64, 1024]
        d1 = self.dec1_1(torch.cat([u1, e1], dim=1))  # [20, 64, 1024]
        
        intermediate = self.final1(d1)  # [20, 1, 1024]
        
        # Second U-Net pass (same structure)
        e1 = self.enc2_1(intermediate)
        p1 = self.pool(e1)
        
        e2 = self.enc2_2(p1)
        p2 = self.pool(e2)
        
        e3 = self.enc2_3(p2)
        p3 = self.pool(e3)
        
        e4 = self.enc2_4(p3)
        p4 = self.pool(e4)
        
        c2 = self.center2(p4)
        
        u4 = self.upsample(c2)
        u4 = self.upconv2_4(u4)
        d4 = self.dec2_4(torch.cat([u4, e4], dim=1))
        
        u3 = self.upsample(d4)
        u3 = self.upconv2_3(u3)
        d3 = self.dec2_3(torch.cat([u3, e3], dim=1))
        
        u2 = self.upsample(d3)
        u2 = self.upconv2_2(u2)
        d2 = self.dec2_2(torch.cat([u2, e2], dim=1))
        
        u1 = self.upsample(d2)
        u1 = self.upconv2_1(u1)
        d1 = self.dec2_1(torch.cat([u1, e1], dim=1))
        
        output = self.final2(d1)
        
        return output  # [20, 1, 1024]