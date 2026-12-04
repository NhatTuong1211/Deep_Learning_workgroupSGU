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
```

* **Input / Output:** Input `[B, 3, 256, 256]` -> logits `[B, 2, 256, 256]` (`0 = Background`, `1 = Pet`).

---

## 2. Cấu hình huấn luyện chuẩn (`shared/config.py`)

* **Dữ liệu & Seeds:** Sử dụng bộ chia chuẩn `data/splits/*.csv` (`train: 5,144` / `val: 1,102` / `test: 1,103`) chạy lặp lại trên 3 hạt giống ngẫu nhiên độc lập: **42, 123, 2026**.
* **Siêu tham số:** 25 epochs, batch size 16, kích thước ảnh `256×256`, chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), bộ tối ưu AdamW (`lr=1e-3`), lịch học CosineAnnealingLR, hàm mất mát `0.5·CrossEntropy + 0.5·Dice`, huấn luyện hỗn hợp độ chính xác (AMP), lưu checkpoint tốt nhất theo `val_mIoU`.
* **Quy ước độ đo:** `mIoU` là trung bình IoU của 2 lớp (Background và Pet); `Dice` chỉ tính trên lớp mục tiêu (Pet).

---

## 3. Kết quả tham chiếu (Tập Test, Mean ± Std của 3 seed)

| Chỉ số đánh giá | Kết quả E0 (3 seeds) | Ghi chú kỹ thuật |
| --- | --- | --- |
| **test_mIoU** | **0.8937 ± 0.0038** | Từng seed: `0.8938` (42), `0.8899` (123), `0.8975` (2026) |
| **test_iou_bg** | **0.9108 ± 0.0030** | IoU lớp nền (Background) |
| **test_iou_pet** | **0.8767 ± 0.0046** | IoU lớp thú cưng (Foreground) |
| **test_dice_pet** | **0.9343 ± 0.0026** | Dice score lớp thú cưng |
| **Số tham số / Kích thước** | **6.98M / 26.69 MB** | 6,979,714 tham số (toàn bộ đều trainable) |
| **Latency (batch 1, Tesla T4)** | **15.46 ± 0.04 ms** | Đo chuẩn trên GPU Tesla T4 (~64.7 FPS) |
| **VRAM huấn luyện đỉnh** | **1510.2 ± 0.2 MB** | Tối đa `1510.3 MB` trong quá trình train |
| **Thời gian huấn luyện** | **23.61 ± 0.12 phút/run** | Trung bình ~56.7s/epoch (tổng 3 run: 70.84 phút) |
| **Tốc độ hội tụ** | **Epoch 9.67 ± 0.58** | Đạt `val_mIoU >= 0.85` ở epoch 9–10; chưa chạm mốc `0.90` |

---

## 4. Lưu ý đối chiếu & Đặc điểm lỗi

* **Phân tích định tính & Lỗi điển hình:** Do thiếu đường nối tắt (Skip Connections) và đặc trưng tiền huấn luyện, E0 thường làm mờ rìa lông mảnh, dễ nhầm lẫn ở các giống chó/mèo có màu lông trùng với nền tối hoặc ảnh bị che khuất một phần (chi tiết từng ảnh xem tại `E0_test_per_image_seed42.csv`).
* **Nội dung thư mục:** Gồm các thư mục con `run{1,2,3}_seed{42,123,2026}/` (`best_model.pth`, `train_log.csv`, `test_metrics.json`) và các tệp tổng hợp `multi_run_summary.csv`, `E0_training_stats.csv`, `E0_efficiency.json`, `E0_test_per_image_seed42.csv`.