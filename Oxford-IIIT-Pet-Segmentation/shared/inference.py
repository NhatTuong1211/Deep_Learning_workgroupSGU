import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Đảm bảo import được baseline.py và unet.py
ROOT_DIR = Path(__file__).resolve().parents[1]
TV2_CODE_DIR = ROOT_DIR / "members" / "TV2_HaiYen" / "code"
if str(TV2_CODE_DIR) not in sys.path:
    sys.path.append(str(TV2_CODE_DIR))

from baseline import PlainCNNBaseline
from unet import UNetResNet34

# Thông số chuẩn hóa khớp với shared/preprocessing.py
IMG_SIZE = (256, 256)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def load_model(arch: str, ckpt_path: str, device: str | None = None) -> torch.nn.Module:
    """
    Nạp mô hình phân đoạn theo tên kiến trúc:
    - arch: 'E0' | 'E1' | 'E2' | 'E3' | 'E4'
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arch = arch.upper()

    if arch == "E0":
        model = PlainCNNBaseline(in_channels=3, num_classes=2, base_channels=32)
    elif arch == "E1":
        model = UNetResNet34(pretrained=False, use_skip=True)
    elif arch == "E2":
        model = UNetResNet34(pretrained=False, use_skip=False)
    elif arch == "E3":
        model = UNetResNet34(pretrained=False, use_skip=True)
    elif arch == "E4":
        # Chỉ E4 cần mã TV3. Các gói huấn luyện E0–E3 có thể chỉ chứa mã TV2.
        if str(ROOT_DIR) not in sys.path:
            sys.path.append(str(ROOT_DIR))
        from members.TV3_PhuongUyen.code.deeplabv3 import DeepLabV3

        model = DeepLabV3(num_classes=2, pretrained=False)
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ: {arch}. Chọn 'E0', 'E1', 'E2', 'E3' hoặc 'E4'.")

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    state_dict = next(
        (ckpt[k] for k in ("model_state_dict", "model_state", "state_dict") if k in ckpt),
        ckpt,
    )
    model.load_state_dict(state_dict)
    return model.to(dev).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, image: Image.Image | np.ndarray) -> dict:
    """
    Dự đoán phân đoạn cho 1 ảnh đầu vào (PIL Image hoặc mảng RGB uint8).
    Trả về dictionary thống nhất cho giao diện Streamlit:
      - 'mask': np.ndarray (H_orig, W_orig) uint8, giá trị {0: Background, 1: Pet}
      - 'prob_pet': np.ndarray (H_orig, W_orig) float32, xác suất lớp Pet [0, 1]
      - 'pet_ratio': float, tỷ lệ diện tích thú cưng trên toàn ảnh
    """
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image).convert("RGB")
    else:
        pil_img = image.convert("RGB")

    orig_w, orig_h = pil_img.size
    dev = next(model.parameters()).device
    x = _transform(pil_img).unsqueeze(0).to(dev)

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]  # [2, 256, 256]

    # Resize xác suất về lại kích thước gốc của ảnh người dùng tải lên
    prob_pet_resized = (
        torch.nn.functional.interpolate(
            probs[1:2].unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        .cpu()
        .numpy()
    )
    mask = (prob_pet_resized >= 0.5).astype(np.uint8)

    return {
        "mask": mask,
        "prob_pet": prob_pet_resized.astype(np.float32),
        "pet_ratio": float(mask.mean()),
    }