"""E2 dùng nguyên decoder của TV2 với cả bốn nhánh ghép đặc trưng bị tắt."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "shared", REPO_ROOT / "members" / "TV2_HaiYen" / "code"):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

import torch
from members.TV2_HaiYen.code.unet import UNetResNet34
from shared.inference import load_model, predict


DEFAULT_E2_CKPT = REPO_ROOT / "experiments" / "E2_UNet_NoSkip" / "run1_seed42" / "best_model.pth"


def build_e2(*, pretrained=True):
    """Train từ ImageNet. Khi nạp checkpoint đầy đủ, dùng pretrained=False."""
    return UNetResNet34(pretrained=pretrained, use_skip=False)


def load_e2_model(ckpt_path=None, device=None):
    """Nạp checkpoint mô hình E2 (U-Net No-Skip) theo giao diện chuẩn hóa của nhóm."""
    path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_E2_CKPT
    return load_model("E2", str(path), device=device)


def predict_e2(model, image):
    """Dự đoán mask, prob_pet và pet_ratio cho 1 ảnh PIL/NumPy RGB qua shared/inference.py."""
    return predict(model, image)


if __name__ == "__main__":
    m = build_e2(pretrained=False)
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 23613954, f"Sai số tham số E2: {n_params}"
    assert all(not getattr(m, f"up{i}").use_skip for i in range(1, 5)), "Vẫn còn nhánh skip bật!"

    e2 = load_e2_model(device="cpu")
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        logits = e2(x)
    assert logits.shape == (1, 2, 256, 256) and torch.isfinite(logits).all()
    print(f"E2 OK | params={n_params:,} | logits={tuple(logits.shape)} | ckpt={DEFAULT_E2_CKPT.name}")

