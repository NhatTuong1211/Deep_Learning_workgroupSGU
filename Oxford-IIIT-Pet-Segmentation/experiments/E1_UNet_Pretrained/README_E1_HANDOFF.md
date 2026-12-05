# Bàn giao E1 (U-Net ResNet34 Pretrained) cho TV3, TV4 và TV5

- **Người bàn giao:** TV2
- **Vai trò:** E1 là mô hình tham chiếu; E2 và E3 chỉ đổi đúng một yếu tố so với E1; `shared/inference.py` là giao diện dự đoán chuẩn hóa cho ứng dụng Streamlit của TV3.
- **Quy tắc chung:** Sau khi nhận gói, không sửa `unet.py`, `shared/` hay cấu hình huấn luyện; nếu cần thay đổi thì báo lại TV2.

---

## 1. Dựng mô hình (`members/TV2_HaiYen/code/unet.py`)

```python
from unet import UNetResNet34

model_e1 = UNetResNet34(pretrained=True,  use_skip=True)    # E1: U-Net đầy đủ         (24.425M tham số)
model_e2 = UNetResNet34(pretrained=True,  use_skip=False)   # E2: chỉ bỏ skip          (23.614M tham số)
model_e3 = UNetResNet34(pretrained=False, use_skip=True)    # E3: chỉ bỏ pretrained    (24.425M tham số)
```

- **Input / Output:** Input `[B, 3, 256, 256]` -> logits `[B, 2, 256, 256]` (`0` = Background, `1` = Pet). Cần bật Internet khi `pretrained=True`.
- **Lưu ý tham số:** E2 ít tham số hơn E1 khoảng `0.81M` (do decoder không nhận kênh skip); cần nêu rõ điểm này khi giải thích kết quả E2.

---

## 2. Cách chạy (Dùng đúng pipeline chung, chỉ đổi model)

```python
from dataset import build_dataloaders      # dùng shared/dataset.py trong gói (có tham số seed)
from train import train_model
from evaluate import evaluate_model

train_loader, val_loader, test_loader = build_dataloaders(num_workers=2, seed=seed)   # seed = 42, 123, 2026

best_ckpt = train_model(
    model=UNetResNet34(pretrained=True, use_skip=False),          # ví dụ E2
    train_loader=train_loader,
    val_loader=val_loader,
    exp_name=f"E2_UNet_NoSkip_run{idx}_seed{seed}",
    save_dir=f"experiments/E2_UNet_NoSkip/run{idx}_seed{seed}",
    drive_save_dir=None,
    config={"epochs": 25, "seed": seed},
    wandb_group="E2_UNet_NoSkip",
    wandb_tags=["E2", "official-25ep", "v2-seed-fix", f"seed-{seed}"],
    resume=False
)

evaluate_model(
    model=UNetResNet34(pretrained=False, use_skip=False),
    ckpt_path=best_ckpt,
    test_loader=test_loader,
    exp_name=f"E2_UNet_NoSkip_run{idx}_seed{seed}",
    save_dir=f"experiments/E2_UNet_NoSkip/run{idx}_seed{seed}",
    drive_project_dir=None,
    num_vis_samples=10
)
```

- **Cấu hình chung (xem `shared/config.py`):** 25 epoch, batch 16, ảnh 256×256, chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), AdamW (`lr=1e-3`), `CosineAnnealingLR`, loss `0.5·CrossEntropy + 0.5·Dice`, AMP, 3 seed `42` / `123` / `2026`, chọn checkpoint theo `val mIoU`.
- **Độ đo & Đánh giá:** `mIoU` = trung bình IoU của Background và Pet; `Dice` chỉ tính lớp Pet. Khi đánh giá truyền `pretrained=False`.

---

## 3. Kết quả tham chiếu (Tập test, Mean ± Std của 3 seed)

| Chỉ số | E0 (Baseline) | E1 (U-Net Pretrained) |
| :--- | :--- | :--- |
| **test_mIoU** | 0.8937 ± 0.0038 | 0.9289 ± 0.0014 |
| **test_iou_bg** | 0.9108 ± 0.0030 | 0.9405 ± 0.0013 |
| **test_iou_pet** | 0.8767 ± 0.0046 | 0.9174 ± 0.0016 |
| **test_dice_pet** | 0.9343 ± 0.0026 | 0.9569 ± 0.0009 |
| **Tham số / kích thước** | 6.98M / 26.69 MB | 24.43M / 93.34 MB |
| **Latency (batch 1, Tesla T4)** | 15.46 ± 0.04 ms | 14.28 ± 0.03 ms |
| **VRAM huấn luyện đỉnh** | 1510 MB | 1819 MB |

- **E1 từng seed:** `0.9273` (42), `0.9300` (123), `0.9295` (2026). Biến thiên giữa seed khoảng `0.002–0.004` mIoU; chênh lệch nhỏ hơn mức này thì chưa kết luận được.
- **Tốc độ hội tụ:** Epoch đạt `val mIoU >= 0.90`: E1 đạt ở epoch 6–8, E0 không đạt.
- **Lưu ý Latency:** Chỉ so sánh được giữa các model đo trên cùng loại GPU.

---

## 4. Lưu ý về dữ liệu

- **Tập dữ liệu:** Dùng nguyên `data/splits/*.csv` (train 5144 / val 1102 / test 1103); ảnh mẫu chung: `data/splits/vis_samples.txt`. Không thiếu file ảnh hay trimap nào.
- **Ảnh mask rỗng:** Có 14 ảnh mask Pet = 0% (train: 11, val: 2, test: 1 là `miniature_pinscher_14`); giữ nguyên theo quyết định của nhóm.
- **Phân tích từng ảnh (seed 42):** E1 tệ hơn E0 ở 173/1103 ảnh (15.7%); 12/1103 ảnh (1.09%) giảm hơn 0.1 IoU (ví dụ `wheaten_terrier_71`, `beagle_171`).

---

## 5. Nội dung thư mục `experiments/E1_UNet_Pretrained/`

- `run{1,2,3}_seed{42,123,2026}/`: `best_model.pth` (nạp E1 từ đây), `train_log.csv`, `test_metrics.json`.
- **Các file tổng hợp:** `multi_run_summary.csv`, `E1_training_stats.csv`, `E1_efficiency.json`, `E0_vs_E1_comparison.csv`, `E1_test_per_image_seed42.csv`.
- **Hình ảnh & Biểu đồ:** `results/figures/E1/`, `results/predictions/E1_UNet_Pretrained/`.

---

## 6. Giao diện Inference chuẩn hóa cho Streamlit (TV3 — `shared/inference.py`)

TV3 sử dụng trực tiếp hai hàm chuẩn trong `shared/inference.py` (hỗ trợ cả CPU và GPU, tự động resize 256×256 + chuẩn hóa ImageNet khớp 100% lúc train và trả kết quả về đúng kích thước ảnh gốc):

```python
from shared.inference import load_model, predict

# Nạp mô hình (hỗ trợ arch: 'E0' | 'E1' | 'E2' | 'E3'; device=None tự chọn CUDA/CPU)
model = load_model(
    arch="E1",
    ckpt_path="experiments/E1_UNet_Pretrained/run1_seed42/best_model.pth",
    device=None
)

# Dự đoán trên ảnh PIL Image hoặc mảng NumPy RGB uint8 (H, W, 3)
result = predict(model, image)
```

- **Định dạng đầu ra `result` (`dict`):**
  - `result["mask"]`: `np.ndarray` kích thước `(H_orig, W_orig)`, kiểu `uint8`, giá trị `{0: Background, 1: Pet}`.
  - `result["prob_pet"]`: `np.ndarray` kích thước `(H_orig, W_orig)`, kiểu `float32`, xác suất lớp Pet trong `[0.0, 1.0]`.
  - `result["pet_ratio"]`: `float`, tỷ lệ diện tích vùng thú cưng trên toàn ảnh.
- **Minh chứng kiểm thử:** Đã kiểm thử thành công trên cả CPU và GPU với ảnh thú cưng thật (log lưu cuối `members/TV2_HaiYen/notebooks/04_e1_analysis.ipynb`, ảnh đối chiếu lưu tại `members/TV2_HaiYen/report/inference_real_pet_check.png`).