# TV5 · Bàn giao E3 và kết quả RQ3

**Thu Hiền · Oxford-IIIT Pet**  
**RQ3** — Khởi tạo encoder bằng trọng số ImageNet ảnh hưởng thế nào đến chất lượng phân đoạn và tốc độ hội tụ của U-Net?

Trong 25 epoch, E1 dùng trọng số ImageNet đạt mIoU trên tập test cao hơn E3 khởi tạo ngẫu nhiên **3,24 điểm phần trăm**. Trung bình, E1 đạt mIoU validation 0,85 sau **1,24 phút**, còn E3 cần **9,26 phút**.

## 1. Thiết kế và kết quả

Cả hai mô hình dùng U-Net ResNet34 với 4 kết nối tắt và 24.424.962 tham số. E3 dùng `pretrained=False`, `use_skip=True`. Mỗi mô hình chạy 3 seed trên Tesla T4. Mỗi lượt dùng checkpoint có mIoU validation cao nhất để đánh giá trên tập test.

| Chỉ số | E1 · ImageNet | E3 · Ngẫu nhiên |
|---|---:|---:|
| mIoU test | 0,9289 ± 0,0014 | 0,8966 ± 0,0020 |
| Dice Pet test | 0,9569 ± 0,0009 | 0,9362 ± 0,0013 |
| IoU Pet test | 0,9174 ± 0,0016 | 0,8801 ± 0,0022 |
| Epoch trung bình lần đầu đạt mIoU validation 0,85 | 1,33 | 9,00 |
| Số lượt đạt mIoU validation 0,90 trong 25 epoch | 3/3 | 0/3 |

Các điểm test là trung bình ± độ lệch chuẩn của 3 seed. Cả 3 lượt E1 đạt ngưỡng 0,90, trung bình ở epoch 7. Với E3, thời gian đạt ngưỡng này vẫn chưa xác định khi kết thúc thí nghiệm.

[Bảng so sánh E1/E3](E1_vs_E3_comparison.csv) · [Số liệu hội tụ](E1_vs_E3_convergence_summary.csv) · [Đồ thị hội tụ](../../results/figures/E3/E1_vs_E3_convergence_curves.png)

## 2. Checkpoint và suy luận

Giải nén `TV5_E3_results.zip` từ notebook huấn luyện vào gốc repo. Mỗi thư mục dưới đây nằm trong `experiments/E3_UNet_Random/` và chứa `best_model.pth`, `train_log.csv` cùng `test_metrics.json`.

| Thư mục | Epoch tốt nhất | mIoU test | Dice Pet test |
|---|---:|---:|---:|
| `run1_seed42/` | 23 | 0,898651 | 0,937606 |
| `run2_seed123/` | 24 | 0,896333 | 0,935945 |
| `run3_seed2026/` | 25 | 0,894755 | 0,935136 |

Chạy từ gốc repo với một ảnh RGB. Hàm `load_e3_model()` mặc định nạp seed 42 để đối chiếu cùng seed với các mô hình khác.

```python
from PIL import Image
from members.TV5_ThuHien.code.unet_random import load_e3_model, predict_e3

model = load_e3_model()
image = Image.open("pet.jpg").convert("RGB")  # Thay bằng đường dẫn ảnh cần phân đoạn
result = predict_e3(model, image)
print(f"Thú cưng chiếm {result['pet_ratio']:.1%} diện tích ảnh")
```

Kết quả gồm mặt nạ `mask`, xác suất từng pixel thuộc vùng thú cưng `prob_pet` và tỷ lệ diện tích `pet_ratio`.

## 3. Tái tạo kết quả và tổng hợp E0–E4

1. Chạy [01-e3-train.ipynb](../../members/TV5_ThuHien/notebooks/01-e3-train.ipynb) trên Kaggle với `tv5_input.zip` và [Oxford-IIIT Pet](https://www.kaggle.com/datasets/julinmaloof/the-oxfordiiit-pet-dataset). Tải gói kết quả và giải nén theo mục 2.
2. Chạy [02_e3_analysis.ipynb](../../members/TV5_ThuHien/notebooks/02_e3_analysis.ipynb) với log E1/E3, checkpoint seed 42 của cả hai mô hình, ảnh và trimap. Xem [kết quả từng ảnh](E3_test_per_image_seed42.csv) và [10 ảnh test đầu tiên](../../results/predictions/E3_UNet_Random/E1_vs_E3_first10_seed42.png).
3. Khi đủ kết quả 5 mô hình, chạy từ gốc repo để kiểm tra và tổng hợp 15 lượt huấn luyện.

```bash
python members/TV5_ThuHien/analysis/aggregate_results.py --strict
```

| Mục đích | Tệp sử dụng |
|---|---|
| Báo cáo mục 4.2, slide 13 và poster | [Bảng E0–E4](../../results/csv/all_models_summary.csv) · [Biểu đồ chất lượng](../../results/figures/summary/all_models_metrics_bar.png) |
| Báo cáo mục 4.5 và slide 15 | [Chất lượng E1/E3](../../results/figures/E3/E1_vs_E3_rq3_metrics.png) · [Hội tụ E1/E3](../../results/figures/E3/E1_vs_E3_convergence_curves.png) |
| Kiểm tra số liệu | [Kết quả theo seed](../../results/csv/all_models_per_seed.csv) · [Nguồn của từng chỉ số](../../results/csv/source_audit_table.csv) |
