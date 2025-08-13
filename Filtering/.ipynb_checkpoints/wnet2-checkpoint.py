import torch.nn as nn
import torch

class WNet1D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(0.01)
        
        # First U-Net
        # Encoder
        self.enc1_1 = self._conv_block(in_channels, 24)
        self.enc1_2 = self._conv_block(24, 48)
        self.enc1_3 = self._conv_block(48, 72)
        self.enc1_4 = self._conv_block(72, 96)
        self.enc1_5 = self._conv_block(96, 120)
        self.enc1_6 = self._conv_block(120, 144)
        self.enc1_7 = self._conv_block(144, 168)
        self.enc1_8 = self._conv_block(168, 192)
        
        # Center
        self.center1 = self._conv_block(192, 192)
        
        # Decoder with proper channel handling
        self.upconv1_8 = self._upconv_block(384, 168)  # 192*2
        self.upconv1_7 = self._upconv_block(336, 144)  # 168*2
        self.upconv1_6 = self._upconv_block(288, 120)  # 144*2
        self.upconv1_5 = self._upconv_block(240, 96)   # 120*2
        self.upconv1_4 = self._upconv_block(192, 72)   # 96*2
        self.upconv1_3 = self._upconv_block(144, 48)   # 72*2
        self.upconv1_2 = self._upconv_block(96, 24)    # 48*2
        self.upconv1_1 = self._upconv_block(48, 24)    # 24*2
        
        self.final1 = nn.Conv1d(24, out_channels, kernel_size=1)
        
        # Second U-Net
        self.enc2_1 = self._conv_block(out_channels, 24)
        self.enc2_2 = self._conv_block(24, 48)
        self.enc2_3 = self._conv_block(48, 72)
        self.enc2_4 = self._conv_block(72, 96)
        self.enc2_5 = self._conv_block(96, 120)
        self.enc2_6 = self._conv_block(120, 144)
        self.enc2_7 = self._conv_block(144, 168)
        self.enc2_8 = self._conv_block(168, 192)

        self.center2 = self._conv_block(192, 192)
        
        self.upconv2_8 = self._upconv_block(384, 168)
        self.upconv2_7 = self._upconv_block(336, 144)
        self.upconv2_6 = self._upconv_block(288, 120)
        self.upconv2_5 = self._upconv_block(240, 96)
        self.upconv2_4 = self._upconv_block(192, 72)
        self.upconv2_3 = self._upconv_block(144, 48)
        self.upconv2_2 = self._upconv_block(96, 24)
        self.upconv2_1 = self._upconv_block(48, 24)
        
        self.final2 = nn.Conv1d(24, out_channels, kernel_size=1)
        
        self.pool = nn.MaxPool1d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
            self.leaky_relu
        )
    
    def _upconv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
            self.leaky_relu
        )

    def forward(self, x):
        # Input shape handling
        if x.dim() == 3 and x.shape[1] != 1:
            x = x.permute(0, 2, 1)
        
        # First U-Net pass
        # Encoder
        e1 = self.enc1_1(x)
        e2 = self.enc1_2(self.pool(e1))
        e3 = self.enc1_3(self.pool(e2))
        e4 = self.enc1_4(self.pool(e3))
        e5 = self.enc1_5(self.pool(e4))
        e6 = self.enc1_6(self.pool(e5))
        e7 = self.enc1_7(self.pool(e6))
        e8 = self.enc1_8(self.pool(e7))
        
        # Center
        c = self.center1(self.pool(e8))

        # Decoder
        u = self.upsample(c)
        u = self.upconv1_8(torch.cat([u, e8], 1))
        u = self.upconv1_7(torch.cat([self.upsample(u), e7], 1))
        u = self.upconv1_6(torch.cat([self.upsample(u), e6], 1))
        u = self.upconv1_5(torch.cat([self.upsample(u), e5], 1))
        u = self.upconv1_4(torch.cat([self.upsample(u), e4], 1))
        u = self.upconv1_3(torch.cat([self.upsample(u), e3], 1))
        u = self.upconv1_2(torch.cat([self.upsample(u), e2], 1))
        u = self.upconv1_1(torch.cat([self.upsample(u), e1], 1))
        
        first_output = self.final1(u)

        # Second U-Net pass
        intermediate = first_output + x
        
        # Encoder
        e1 = self.enc2_1(intermediate)
        e2 = self.enc2_2(self.pool(e1))
        e3 = self.enc2_3(self.pool(e2))
        e4 = self.enc2_4(self.pool(e3))
        e5 = self.enc2_5(self.pool(e4))
        e6 = self.enc2_6(self.pool(e5))
        e7 = self.enc2_7(self.pool(e6))
        e8 = self.enc2_8(self.pool(e7))
        
        # Center
        c = self.center2(self.pool(e8))

        # Decoder
        u = self.upsample(c)
        u = self.upconv2_8(torch.cat([u, e8], 1))
        u = self.upconv2_7(torch.cat([self.upsample(u), e7], 1))
        u = self.upconv2_6(torch.cat([self.upsample(u), e6], 1))
        u = self.upconv2_5(torch.cat([self.upsample(u), e5], 1))
        u = self.upconv2_4(torch.cat([self.upsample(u), e4], 1))
        u = self.upconv2_3(torch.cat([self.upsample(u), e3], 1))
        u = self.upconv2_2(torch.cat([self.upsample(u), e2], 1))
        u = self.upconv2_1(torch.cat([self.upsample(u), e1], 1))
        
        return self.final2(u)