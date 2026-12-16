"""Backend - Khởi tạo kiến trúc và nạp checkpoint cho ứng dụng PetSeg (TV3 - Phương Uyên).

Nguyên tắc lựa chọn checkpoint:
- Mô hình mặc định triển khai: E1 (U-Net ResNet34 Pretrained) — đạt Validation mIoU trung bình
  cao nhất toàn nhóm (0.9264 ± 0.0008), sử dụng checkpoint Seed 2026 (Epoch 25, Val mIoU = 0.927318).
- Trỏ trực tiếp tới thư mục experiments/ của repo để không sao chép trùng file trọng số (~93 MB).
- Hỗ trợ đường dẫn dự phòng app/checkpoints/best_model.pth khi lưu checkpoint riêng.
"""
from __future__ import annotations

from pathlib import Path
import torch

from shared.inference import load_model as _shared_load_model

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

DEFAULT_ARCH = "E1"

# Danh mục mô hình E0–E4 (mỗi mô hình chọn đúng run đạt Validation mIoU cao nhất, không chọn theo Test)
MODEL_REGISTRY: dict[str, dict[str, object]] = {
    "E1": {
        "label": "E1 · U-Net (ResNet34 Pretrained) — Mặc định",
        "repo_ckpt": "experiments/E1_UNet_Pretrained/run3_seed2026/best_model.pth",
        "seed": 2026,
        "epoch": 25,
        "val_miou": 0.927318,
    },
    "E4": {
        "label": "E4 · DeepLabV3 (ResNet34 Pretrained)",
        "repo_ckpt": "experiments/E4_DeepLabV3/run2_seed123/best_model.pth",
        "seed": 123,
        "epoch": 23,
        "val_miou": 0.926302,
    },
    "E2": {
        "label": "E2 · U-Net No-Skip (Ablation RQ2)",
        "repo_ckpt": "experiments/E2_UNet_NoSkip/run3_seed2026/best_model.pth",
        "seed": 2026,
        "epoch": 25,
        "val_miou": 0.926263,
    },
    "E3": {
        "label": "E3 · U-Net Random Encoder (Ablation RQ3)",
        "repo_ckpt": "experiments/E3_UNet_Random/run1_seed42/best_model.pth",
        "seed": 42,
        "epoch": 23,
        "val_miou": 0.896027,
    },
    "E0": {
        "label": "E0 · Baseline CNN Encoder–Decoder",
        "repo_ckpt": "experiments/E0_Baseline/run3_seed2026/best_model.pth",
        "seed": 2026,
        "epoch": 22,
        "val_miou": 0.895350,
    },
}


def get_default_device() -> torch.device:
    """Tự động chọn thiết bị suy luận khả dụng: CUDA -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_checkpoint_path(checkpoint_path: str | Path | None = None, arch: str = DEFAULT_ARCH) -> Path:
    """Xác định đường dẫn thực tế của checkpoint.

    Thứ tự ưu tiên:
    1. Đường dẫn truyền trực tiếp qua `checkpoint_path` (nếu tồn tại).
    2. Đường dẫn chuẩn trong `experiments/` của repository.
    3. Đường dẫn dự phòng: `app/checkpoints/<arch>_best_model.pth`
       hoặc `app/checkpoints/best_model.pth` (cho mô hình mặc định E1).
    """
    arch_key = arch.upper()
    if arch_key not in MODEL_REGISTRY:
        raise ValueError(f"Kiến trúc '{arch}' không hợp lệ. Hỗ trợ: {list(MODEL_REGISTRY.keys())}.")

    candidates: list[Path] = []
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        candidates.append(p if p.is_absolute() else (REPO_ROOT / p))
        if not p.is_absolute():
            candidates.append(APP_DIR / p)

    repo_rel = str(MODEL_REGISTRY[arch_key]["repo_ckpt"])
    candidates.append(REPO_ROOT / repo_rel)
    candidates.append(APP_DIR / "checkpoints" / f"{arch_key.lower()}_best_model.pth")
    if arch_key == DEFAULT_ARCH:
        candidates.append(APP_DIR / "checkpoints" / "best_model.pth")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    checked_str = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Không tìm thấy file trọng số cho mô hình {arch_key}. Đã kiểm tra các đường dẫn:\n  - {checked_str}"
    )


def load_model(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
    arch: str = DEFAULT_ARCH,
) -> torch.nn.Module:
    """Khởi tạo kiến trúc, nạp checkpoint và chuyển sang chế độ evaluation.

    Tuân thủ giao diện bàn giao `load_model(checkpoint_path, device)` cho Frontend,
    đồng thời hỗ trợ tham số `arch` ('E0'..'E4', mặc định 'E1') cho menu chọn mô hình ở Sidebar.
    """
    dev = torch.device(device) if device is not None else get_default_device()
    resolved_ckpt = resolve_checkpoint_path(checkpoint_path=checkpoint_path, arch=arch)

    try:
        return _shared_load_model(arch=arch.upper(), ckpt_path=str(resolved_ckpt), device=str(dev))
    except Exception as exc:
        raise RuntimeError(
            f"Lỗi khi nạp checkpoint '{resolved_ckpt.name}' cho mô hình {arch.upper()} trên {dev}: {exc}"
        ) from exc
