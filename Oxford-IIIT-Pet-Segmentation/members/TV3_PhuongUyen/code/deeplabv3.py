
"""
DeepLabV3 with ResNet34 Encoder for Oxford-IIIT Pet Segmentation.

Experiment: E4
Member: TV3

Architecture:
    Backbone: ResNet34 (ImageNet pretrained)
    Output stride: 16
    ASPP: Atrous rates (6, 12, 18)
    Segmentation Head: 2 classes

Input:
    [B, 3, H, W]

Output:
    [B, num_classes, H, W]

Compatible with the shared training pipeline:
    logits = model(imgs)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet34, ResNet34_Weights



# 1. RESNET34 ENCODER


class ResNet34Encoder(nn.Module):
    """
    ResNet34 Encoder with Output Stride = 16.

    Args:
        pretrained (bool):
            True: sử dụng trọng số pretrained ImageNet.
            False: khởi tạo trọng số ngẫu nhiên.

    Output:
        Feature map [B, 512, H/16, W/16].
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            ResNet34_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )

        backbone = resnet34(weights=weights)

        # Stem
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        # Residual stages
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Điều chỉnh Layer4 để đạt Output Stride = 16.
        # Bỏ stride = 2 tại block đầu tiên.
        self.layer4[0].conv1.stride = (1, 1)

        if self.layer4[0].downsample is not None:
            self.layer4[0].downsample[0].stride = (1, 1)

        # Áp dụng dilation = 2 cho các block còn lại.
        for block in self.layer4[1:]:
            block.conv1.dilation = (2, 2)
            block.conv1.padding = (2, 2)

            block.conv2.dilation = (2, 2)
            block.conv2.padding = (2, 2)

        self.out_channels = 512

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x



# 2. ASPP CONVOLUTION BRANCH


class ASPPConv(nn.Sequential):
    """
    Atrous Convolution branch.
    """

    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )



# 3. ASPP IMAGE POOLING BRANCH


class ASPPPooling(nn.Sequential):
    """
    Image Pooling branch.

    Sử dụng Adaptive Average Pooling để thu thập
    thông tin ngữ cảnh toàn cục.

    Sử dụng BatchNorm2d để chuẩn hóa đặc trưng.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]

        x = super().forward(x)

        x = F.interpolate(
            x,
            size=size,
            mode="bilinear",
            align_corners=False
        )

        return x



# 4. ASPP MODULE


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling.

    Gồm 5 nhánh:
        1. 1x1 Convolution
        2. Atrous Convolution (rate = 6)
        3. Atrous Convolution (rate = 12)
        4. Atrous Convolution (rate = 18)
        5. Image Pooling

    Concatenate 5 nhánh và project về 256 channels.
    """

    def __init__(
        self,
        in_channels=512,
        out_channels=256,
        atrous_rates=(6, 12, 18)
    ):
        super().__init__()

        self.branches = nn.ModuleList()

        # Branch 1: 1x1 Convolution
        self.branches.append(
            nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )

        # Branch 2, 3, 4: Atrous Convolution
        for rate in atrous_rates:
            self.branches.append(
                ASPPConv(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    dilation=rate
                )
            )

        # Branch 5: Image Pooling
        self.branches.append(
            ASPPPooling(
                in_channels=in_channels,
                out_channels=out_channels
            )
        )

        # Concatenate 5 branches.
        self.project = nn.Sequential(
            nn.Conv2d(
                out_channels * len(self.branches),
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        features = [
            branch(x)
            for branch in self.branches
        ]

        x = torch.cat(features, dim=1)
        x = self.project(x)

        return x



# 5. DEEPLABV3 MODEL


class DeepLabV3(nn.Module):
    """
    DeepLabV3 with ResNet34 pretrained Encoder.

    Args:
        num_classes (int):
            Số lớp phân đoạn.
            Class 0: Background
            Class 1: Pet

        pretrained (bool):
            Có sử dụng pretrained ImageNet hay không.

    Input:
        Tensor [B, 3, H, W]

    Output:
        Tensor [B, num_classes, H, W]
    """

    def __init__(
        self,
        num_classes=2,
        pretrained=True
    ):
        super().__init__()

        # ResNet34 Encoder
        self.encoder = ResNet34Encoder(
            pretrained=pretrained
        )

        # ASPP
        self.aspp = ASPP(
            in_channels=self.encoder.out_channels,
            out_channels=256,
            atrous_rates=(6, 12, 18)
        )

        # Segmentation Head
        self.classifier = nn.Sequential(
            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),

            nn.Conv2d(
                256,
                num_classes,
                kernel_size=1
            )
        )

        self.num_classes = num_classes

    def forward(self, x):
        input_size = x.shape[-2:]

        # Feature extraction
        features = self.encoder(x)

        # Atrous Spatial Pyramid Pooling
        features = self.aspp(features)

        # Pixel-wise classification
        logits = self.classifier(features)

        # Upsample về kích thước ảnh đầu vào
        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return logits



# 6. MODEL INFORMATION


def count_parameters(model):
    """Đếm tổng số và số tham số có thể huấn luyện."""

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params
    }



# 7. UNIT TEST


if __name__ == "__main__":

    print("TEST DEEPLABV3 RESNET34")

    # Kiểm tra kiến trúc trước, không tải pretrained.
    model = DeepLabV3(
        num_classes=2,
        pretrained=False
    )

    model.eval()

    dummy_input = torch.randn(
        2, 3, 256, 256
    )

    with torch.no_grad():
        features = model.encoder(dummy_input)
        output = model(dummy_input)

    print("\nInput shape:", dummy_input.shape)
    print("Encoder feature shape:", features.shape)
    print("Output shape:", output.shape)

    params = count_parameters(model)

    print(
        "\nTotal parameters:",
        f"{params['total_params']:,}"
    )

    print(
        "Trainable parameters:",
        f"{params['trainable_params']:,}"
    )

    # Kiểm tra cấu trúc ASPP Pooling
    print("\nASPP Pooling:")
    print(model.aspp.branches[4])

    assert isinstance(
        model.aspp.branches[4][2],
        nn.BatchNorm2d
    ), "ASPP Pooling chưa sử dụng BatchNorm2d!"

    expected_feature_shape = (2, 512, 16, 16)
    expected_output_shape = (2, 2, 256, 256)

    assert tuple(features.shape) == expected_feature_shape, (
        f"Encoder feature shape không đúng. "
        f"Expected {expected_feature_shape}, "
        f"got {tuple(features.shape)}"
    )

    assert tuple(output.shape) == expected_output_shape, (
        f"Output shape không đúng. "
        f"Expected {expected_output_shape}, "
        f"got {tuple(output.shape)}"
    )

    assert torch.isfinite(output).all(), (
        "Output chứa NaN hoặc Inf!"
    )

    # Kiểm tra Forward + Backward ở chế độ Training
    model.train()

    train_input = torch.randn(
        2, 3, 256, 256
    )

    train_output = model(train_input)
    loss = train_output.mean()
    loss.backward()

    print("\n[OK] ASPP Pooling sử dụng BatchNorm2d.")
    print("[OK] Output Stride = 16.")
    print("[OK] Output shape chính xác.")
    print("[OK] Output không chứa NaN/Inf.")
    print("[OK] Forward + Backward thành công.")
    print("[OK] DeepLabV3 model hoạt động bình thường.")
