"""E1 - U-Net với encoder ResNet34 (TV2).

Một lớp duy nhất dùng cho E1, E2, E3 để các ablation chỉ đổi ĐÚNG MỘT yếu tố:
    E1: UNetResNet34(pretrained=True,  use_skip=True)    # mô hình tham chiếu
    E2: UNetResNet34(pretrained=True,  use_skip=False)   # chỉ bỏ skip connections
    E3: UNetResNet34(pretrained=False, use_skip=True)    # chỉ bỏ pretrained

Giao diện giống baseline.py:  x [B,3,H,W]  ->  logits [B,num_classes,H,W]
H, W phải chia hết cho 32 (256 là hợp lệ).

Kích thước đặc trưng với ảnh 256x256:
    stem   : 64  x 128x128   (conv1+bn+relu)
    layer1 : 64  x  64x64    (maxpool + layer1)
    layer2 : 128 x  32x32
    layer3 : 256 x  16x16
    layer4 : 512 x   8x8     (bottleneck)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """Upsample x2 (ConvTranspose) -> (tuỳ chọn) concat skip -> DoubleConv."""

    def __init__(self, in_ch, skip_ch, out_ch, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        conv_in = in_ch // 2 + (skip_ch if use_skip else 0)
        self.conv = DoubleConv(conv_in, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.use_skip:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetResNet34(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, use_skip=True, freeze_encoder=False):
        super().__init__()
        self.pretrained = pretrained
        self.use_skip = use_skip

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        enc = resnet34(weights=weights)

        # ---- Encoder ----
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)      # 64  @ 1/2
        self.pool = enc.maxpool
        self.layer1 = enc.layer1                                      # 64  @ 1/4
        self.layer2 = enc.layer2                                      # 128 @ 1/8
        self.layer3 = enc.layer3                                      # 256 @ 1/16
        self.layer4 = enc.layer4                                      # 512 @ 1/32

        if freeze_encoder:
            for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
                for p in m.parameters():
                    p.requires_grad = False

        # ---- Decoder ----
        self.up4 = UpBlock(512, 256, 256, use_skip)   # 1/32 -> 1/16, skip = layer3
        self.up3 = UpBlock(256, 128, 128, use_skip)   # 1/16 -> 1/8,  skip = layer2
        self.up2 = UpBlock(128, 64, 64, use_skip)     # 1/8  -> 1/4,  skip = layer1
        self.up1 = UpBlock(64, 64, 64, use_skip)      # 1/4  -> 1/2,  skip = stem
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)   # 1/2 -> 1/1
        self.final_conv = DoubleConv(32, 32)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)                  # 64  @ 1/2
        s1 = self.layer1(self.pool(s0))    # 64  @ 1/4
        s2 = self.layer2(s1)               # 128 @ 1/8
        s3 = self.layer3(s2)               # 256 @ 1/16
        s4 = self.layer4(s3)               # 512 @ 1/32

        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        d = self.final_conv(self.final_up(d))
        return self.head(d)


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


if __name__ == "__main__":
    # Kiểm tra shape và số tham số (pretrained=False để khỏi tải trọng số)
    x = torch.randn(2, 3, 256, 256)
    for name, kw in {
        "E1 (pretrained, skip)": dict(pretrained=False, use_skip=True),
        "E2 (no skip)": dict(pretrained=False, use_skip=False),
        "E3 (random init, skip)": dict(pretrained=False, use_skip=True),
    }.items():
        m = UNetResNet34(**kw).eval()
        with torch.no_grad():
            y = m(x)
        print(f"{name:26s} out={tuple(y.shape)}  params={count_params(m)/1e6:.2f}M")