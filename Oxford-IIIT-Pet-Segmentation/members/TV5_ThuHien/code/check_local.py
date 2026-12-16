"""Kiểm thử cục bộ (Smoke Test) cho E1 và E3 trên 1 mẫu validation, không cập nhật trọng số."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(root),
    str(root / "shared"),
    str(root / "members" / "TV2_HaiYen" / "code"),
    str(Path(__file__).resolve().parent),
]

import torch
from dataset import OxfordPetSegmentationDataset
from preprocessing import find_raw_dirs, load_split_config
from metrics import CombinedCEDiceLoss
from unet import UNetResNet34
from unet_random import build_e3, EXPECTED_E3_PARAMS


def locate_raw_dir(repo_root: Path) -> str:
    for candidate in (repo_root / "data" / "raw", repo_root / "data", repo_root.parent / "data", repo_root.parents[1] / "data"):
        if not candidate.exists():
            continue
        try:
            find_raw_dirs(str(candidate))
            return str(candidate)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "Không tìm thấy thư mục dữ liệu Oxford-IIIT Pet (gồm images/ và trimaps/). "
        "Hãy đặt dữ liệu vào Oxford-IIIT-Pet-Segmentation/data/raw/ hoặc Final_Project/data/."
    )


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    splits = root / "data" / "splits"
    cfg = load_split_config(str(splits / "split_config.json"))
    cfg["raw_dir"] = locate_raw_dir(root)

    val = OxfordPetSegmentationDataset(str(splits / "val.csv"), cfg, is_train=False)
    sample_idx = val.stems.index("Egyptian_Mau_14") if "Egyptian_Mau_14" in val.stems else 0
    x, y = val[sample_idx]
    x, y = x[None].to(device), y[None].to(device)
    print(f"Device={device} | Sample={val.stems[sample_idx]} | x={tuple(x.shape)} | y={tuple(y.shape)}")

    # 1. Kiểm tra checkpoint E1 tham chiếu từ TV2
    e1_ckpt = root / "experiments" / "E1_UNet_Pretrained" / "run1_seed42" / "best_model.pth"
    e1 = UNetResNet34(pretrained=False, use_skip=True)
    e1_state = torch.load(e1_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    e1.load_state_dict(e1_state)
    e1_stem_w = e1.stem[0].weight.detach().cpu().clone()
    n_e1 = sum(p.numel() for p in e1.parameters())

    with torch.no_grad():
        z1 = e1.eval().to(device)(x)
        assert z1.shape == (1, 2, 256, 256) and torch.isfinite(z1).all()
    print(f"E1 OK | shape={tuple(z1.shape)} | params={n_e1:,}")
    del e1, z1

    # 2. Kiểm tra E3 (Random Encoder, giữ nguyên 4 skip connections)
    torch.manual_seed(42)
    e3 = build_e3(pretrained=False)
    n_e3 = sum(p.numel() for p in e3.parameters())
    assert n_e3 == EXPECTED_E3_PARAMS == n_e1, f"Số tham số E3 ({n_e3}) phải bằng E1 ({n_e1})"
    assert all(getattr(e3, f"up{i}").use_skip for i in range(1, 5)), "E3 phải bật đủ 4 nhánh skip"
    assert not torch.allclose(e3.stem[0].weight.detach().cpu(), e1_stem_w), "Trọng số encoder E3 trùng với E1!"

    e3 = e3.to(device).train()
    z3 = e3(x)
    assert z3.shape == (1, 2, 256, 256)
    loss = CombinedCEDiceLoss()(z3, y)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in e3.parameters() if p.requires_grad)
    print(f"E3 forward/backward OK | shape={tuple(z3.shape)} | params={n_e3:,} | loss={loss.item():.4f}")
