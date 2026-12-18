# Bàn giao E2 U-Net ResNet34 Không Skip Connections

**[Tải checkpoint E2 trên Google Drive](https://drive.google.com/drive/folders/17brLIrPBTLNjNccdaydwz_QHHwqCOXP6?usp=sharing)**. Để chạy ví dụ suy luận ở mục 4, đặt checkpoint của seed 42 tại `experiments/E2_UNet_NoSkip/run1_seed42/best_model.pth`.

- **Người thực hiện:** Nguyễn Châu Nhật Tường - TV4
- **Câu hỏi nghiên cứu (RQ2):** Khi bỏ cả 4 kết nối tắt (skip connections) của U-Net, độ chính xác phân đoạn thú cưng và chất lượng đường biên thay đổi thế nào?
- **Nguyên tắc kiểm soát Ablation:** E2 kế thừa trực tiếp UNetResNet34 từ members/TV2_HaiYen/code/unet.py với duy nhất `use_skip=False` (tắt 4 nhánh `up4..up1`), giữ nguyên encoder ResNet34 (`IMAGENET1K_V1`), split `5144 / 1102 / 1103`, border policy `merge_3_to_pet_1`, augmentation, loss `0.5·CE + 0.5·Dice`, AdamW (`lr=1e-3`), `CosineAnnealingLR`, 25 epochs và 3 seeds `42 / 123 / 2026`.

---

## 1. Dựng mô hình & khác biệt kiến trúc (`members/TV4_NhatTuong/code/unet_no_skip.py`)

```python
from members.TV4_NhatTuong.code.unet_no_skip import build_e2, load_e2_model, predict_e2

# Khởi tạo huấn luyện từ ImageNet (bỏ cả 4 skip connections)
model_e2 = build_e2(pretrained=True)   # 23,613,954 tham số (23.614M), checkpoint 90.25 MB
```

- **Khác biệt tham số so với E1:** E1 có 24,424,962 tham số (24.425M, 93.34 MB), E2 có 23,613,954 tham số (23.614M, 90.25 MB) — ít hơn 811,008 tham số (-0.811M, -3.32%) vì tầng DoubleConv đầu mỗi UpBlock không nhận thêm kênh nối tắt (`in_ch // 2` thay vì `in_ch // 2 + skip_ch`).

---

## 2. Kết quả định lượng 3 seeds & trả lời RQ2

### 2.1. Tổng hợp 3 seeds (`42`, `123`, `2026`) trên tập Test (`Tesla T4`, Kaggle)

| Chỉ số | E1 (Có Skip) | E2 (Không Skip) | Chênh lệch (`E1 - E2`) | Paired Diff (Mean ± Std) |
|---|---:|---:|---:|---:|
| **test_mIoU** | `0.9289 ± 0.0014` | `0.9266 ± 0.0008` | **`+0.0023`** | `+0.0023 ± 0.0007` |
| **test_iou_bg** | `0.9405 ± 0.0013` | `0.9387 ± 0.0007` | **`+0.0018`** | `+0.0018 ± 0.0006` |
| **test_iou_pet** | `0.9174 ± 0.0016` | `0.9145 ± 0.0010` | **`+0.0029`** | `+0.0029 ± 0.0009` |
| **test_dice_pet** | `0.9569 ± 0.0009` | `0.9553 ± 0.0005` | **`+0.0016`** | `+0.0016 ± 0.0005` |
| **best_val_mIoU** | `0.9264 ± 0.0008` | `0.9259 ± 0.0003` | `+0.0005` | `+0.0005 ± 0.0005` |
| **Tham số / Kích thước `.pth`** | `24.425M` / `93.34 MB` | `23.614M` / `90.25 MB` | `+0.811M` / `+3.09 MB` | — |
| **Inference Latency (`batch=1`, T4)** | `14.28 ± 0.03 ms` | `12.99 ± 0.05 ms` | `+1.29 ms` | `+1.29 ± 0.07 ms` |
| **Train Peak VRAM (`batch=16`, AMP)** | `1818.9 MB` | `1354.9 ± 2.4 MB` (max `1357.7`) | **`+464.0 MB`** | `+464.0 ± 2.4 MB` |

- **E2 từng seed (`test_mIoU` / `test_dice_pet` / `best_epoch`):**
  - `seed 42`: `0.925669` / `0.954732` / epoch `23` (Val ≥ 0.85 tại ep `2`, ≥ 0.90 tại ep `9`)
  - `seed 123`: `0.926920` / `0.955504` / epoch `23` (Val ≥ 0.85 tại ep `2`, ≥ 0.90 tại ep `8`)
  - `seed 2026`: `0.927249` / `0.955767` / epoch `25` (Val ≥ 0.85 tại ep `2`, ≥ 0.90 tại ep `8`)

### 2.2. Phân tích vùng biên & từng ảnh (Seed 42 — `1,103` ảnh Test)

| Chỉ số vùng biên (`256×256`) | E1 (Có Skip) | E2 (Không Skip) | Chênh lệch (`E1 - E2`) |
|---|---:|---:|---:|
| **Global Boundary IoU (`d = 3 px`)** | `0.3023` | `0.2762` | **`+0.0262`** (giảm `8.7%` so với E1) |
| **Mean per-image Boundary IoU (`d = 3 px`)** | `0.3125` | `0.2840` | **`+0.0285`** (giảm `9.1%` so với E1) |
| **Tỷ lệ lỗi pixel vùng biên Trimap-3** | `12.10%` | `13.86%` | **`-1.75%`** (E2 lỗi biên tăng `+14.5%` tương đối) |
| **Tỷ lệ lỗi pixel vùng lõi Pet (Trimap-1)** | `0.99%` | `1.03%` | `-0.04%` |
| **Tỷ lệ lỗi pixel vùng nền (Trimap-2)** | `3.35%` | `3.11%` | `+0.24%` |
| **Số ảnh E1 thắng / E2 thắng (Pet IoU)** | `698` (`63.3%`) | `404` (`36.6%`) | Hòa `1` (`miniature_pinscher_14`) |
| **Số ảnh E1 thắng / E2 thắng (Boundary IoU)** | `776` (`70.4%`) | `325` (`29.5%`) | Hòa `2` |

- **Kết luận RQ2:** Khi loại bỏ 4 skip connections, chỉ số toàn cục chỉ giảm nhẹ (`-0.0023` mIoU, `-0.0029` IoU Pet) vì phần thân thú cưng diện tích lớn đã được bottleneck `ResNet34` pretrained nhận diện tốt. Tuy nhiên, **mất mát thực sự tập trung ở vùng biên tần số cao**: Boundary IoU (`d = 3 px`) sụt tới **`0.0262` (giảm `8.7%` so với E1)**, sai số trên dải biên Trimap-3 tăng từ **`12.10%` lên `13.86%`** (`+14.5%` tương đối), và E1 thắng E2 về độ nét biên trên **`776 / 1,103` (`70.4%`)** ảnh test (rõ nhất ở lông xù, tai nhọn và chân mảnh như `pomeranian_25`, `chihuahua_90`, `Bengal_26`, `boxer_139`). Đổi lại, bỏ skip giúp E2 tiết kiệm **`~25.4%` VRAM lúc train (`464 MB`)** và suy luận nhanh hơn **`1.29 ms/ảnh` (`~9.0%`)**.

---

## 3. Danh sách tệp bàn giao của TV4

- **Mã nguồn & Notebooks:**
  - `members/TV4_NhatTuong/code/unet_no_skip.py` (`build_e2`, `load_e2_model`, `predict_e2`)
  - `members/TV4_NhatTuong/code/check_mac.py` (kiểm thử local trên macOS)
  - `members/TV4_NhatTuong/notebooks/01_e2_train.ipynb` (train + eval 3 seeds trên Kaggle Tesla T4)
  - `members/TV4_NhatTuong/notebooks/02_e2_analysis.ipynb` (phân tích 3 seeds, Boundary IoU, biểu đồ và kiểm thử inference)
- **Kết quả & Bảng số liệu (`experiments/E2_UNet_NoSkip/`):**
  - `run{1,2,3}_seed{42,123,2026}/`: `best_model.pth`, `train_log.csv`, `test_metrics.json`
  - `multi_run_summary.csv` (bảng từng seed cho TV5)
  - `E2_training_stats.csv` (thời gian train, VRAM, epoch đạt `0.85`/`0.90` cho TV5)
  - `E2_efficiency.json` (hiệu quả tính toán cho TV5)
  - `E1_vs_E2_comparison.csv` (đối chiếu E1 vs E2 trung bình ± std và paired diff)
  - `E2_test_per_image_seed42.csv` (Pet IoU & Boundary IoU trên từng ảnh trong 1,103 ảnh test)
  - `E1_vs_E2_boundary_summary_seed42.csv` (tóm tắt chất lượng vùng biên & Trimap-3)
- **Biểu đồ & Ảnh dự đoán:**
  - `results/figures/E2/E2_training_curves.png`
  - `results/figures/E2/E1_vs_E2_rq2_metrics.png`
  - `results/predictions/E2_UNet_NoSkip/E2_UNet_NoSkip_run{1,2,3}_seed{42,123,2026}_test_samples.png`
  - `results/predictions/E2_UNet_NoSkip/E1_vs_E2_first10_seed42.png`
  - `results/predictions/E2_UNet_NoSkip/E1_vs_E2_boundary_top8_seed42.png`

---

## 4. Giao diện Inference cho Streamlit

```python
from shared.inference import load_model, predict

model_e2 = load_model(
    arch="E2",
    ckpt_path="experiments/E2_UNet_NoSkip/run1_seed42/best_model.pth",
    device=None,
)
result = predict(model_e2, image)  # trả về {"mask": uint8(H,W), "prob_pet": float32(H,W), "pet_ratio": float}
```

Hoặc dùng trực tiếp wrapper:

```python
from members.TV4_NhatTuong.code.unet_no_skip import load_e2_model, predict_e2

model_e2 = load_e2_model()
result = predict_e2(model_e2, image)
```
