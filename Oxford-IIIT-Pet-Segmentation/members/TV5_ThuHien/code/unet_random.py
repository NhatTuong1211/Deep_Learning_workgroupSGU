"""E3 - U-Net ResNet34 với encoder khởi tạo ngẫu nhiên (TV5 - Thu Hiền).

Nguyên tắc kiểm soát Ablation (RQ3):
- Kế thừa trực tiếp lớp UNetResNet34 từ members/TV2_HaiYen/code/unet.py.
- Giữ nguyên cả 4 nhánh skip connections (use_skip=True) và đúng 24,424,962 tham số như E1.
- Chỉ thay đổi duy nhất cách khởi tạo encoder: pretrained=False (random initialization) thay vì ImageNet.
"""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "shared", REPO_ROOT / "members" / "TV2_HaiYen" / "code"):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

import torch
from unet import UNetResNet34
from inference import load_model, predict


DEFAULT_E3_CKPT = REPO_ROOT / "experiments" / "E3_UNet_Random" / "run1_seed42" / "best_model.pth"
EXPECTED_E3_PARAMS = 24_424_962


def build_e3(*, pretrained: bool = False) -> UNetResNet34:
    """Khởi tạo mô hình E3 (U-Net ResNet34 Random Encoder, bật đủ 4 skip connections).

    Bắt buộc giữ pretrained=False cả khi huấn luyện lẫn khi nạp checkpoint
    để đảm bảo biến độc lập duy nhất của RQ3 là khởi tạo ngẫu nhiên so với E1.
    """
    if pretrained:
        raise ValueError("E3 (Random Encoder) bắt buộc dùng pretrained=False để kiểm soát ablation RQ3.")
    return UNetResNet34(pretrained=False, use_skip=True)


def load_e3_model(ckpt_path=None, device=None) -> torch.nn.Module:
    """Nạp checkpoint mô hình E3 (U-Net Random Encoder) theo giao diện chuẩn hóa của nhóm."""
    path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_E3_CKPT
    return load_model("E3", str(path), device=device)


def predict_e3(model: torch.nn.Module, image) -> dict:
    """Dự đoán mask, prob_pet và pet_ratio cho 1 ảnh PIL/NumPy RGB qua shared/inference.py."""
    return predict(model, image)


if __name__ == "__main__":
    m = build_e3(pretrained=False)
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == EXPECTED_E3_PARAMS, f"Sai số tham số E3: {n_params} != {EXPECTED_E3_PARAMS}"
    assert m.pretrained is False, "E3 không được bật cờ pretrained!"
    assert all(getattr(m, f"up{i}").use_skip for i in range(1, 5)), "E3 phải bật đủ cả 4 nhánh skip!"

    if DEFAULT_E3_CKPT.is_file():
        e3 = load_e3_model(device="cpu")
        ckpt_status = f"ckpt={DEFAULT_E3_CKPT.name}"
    else:
        e3 = m.eval()
        ckpt_status = "chưa có best_model.pth (kiểm tra kiến trúc rỗng)"

    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        logits = e3(x)
    assert logits.shape == (1, 2, 256, 256) and torch.isfinite(logits).all()
    print(f"E3 OK | params={n_params:,} | skip=4/4 | logits={tuple(logits.shape)} | {ckpt_status}")
