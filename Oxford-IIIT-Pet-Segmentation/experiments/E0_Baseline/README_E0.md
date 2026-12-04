# Thực nghiệm E0 — Plain CNN Baseline (Encoder-Decoder thuần túy)

- **Người thực hiện:** TV2
- **Vai trò:** Mô hình cơ sở (Baseline) dùng làm mốc đối chiếu định lượng và trực quan cho toàn bộ các kiến trúc U-Net (E1–E3) và DeepLabV3 (E4).
- **Đặc điểm kiến trúc:** Mạng CNN Encoder–Decoder 4 tầng đối xứng (`base_channels=32`), khởi tạo trọng số ngẫu nhiên (không dùng Pretrained Encoder) và **không sử dụng Skip Connections**.

---

## 1. Cách khởi tạo và nạp trọng số (`members/TV2_HaiYen/code/baseline.py`)

```python
import torch
from baseline import PlainCNNBaseline

# Khởi tạo mô hình E0 (6.98M tham số)
model_e0 = PlainCNNBaseline(in_channels=3, num_classes=2, base_channels=32)

# Nạp trọng số tốt nhất từ run1 (seed 42)
ckpt = torch.load("experiments/E0_Baseline/run1_seed42/best_model.pth", map_location="cpu")
model_e0.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
model_e0.eval()