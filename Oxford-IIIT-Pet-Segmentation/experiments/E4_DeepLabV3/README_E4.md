# E4 – DeepLabV3 with ResNet34 Pretrained

Thành viên phụ trách: Phương Uyên

## 1. Giới thiệu

E4 triển khai kiến trúc DeepLabV3 với ResNet34 Pretrained trên ImageNet làm Backbone, áp dụng cho bài toán phân đoạn ảnh thú cưng trên bộ dữ liệu Oxford-IIIT Pet.

Mô hình sử dụng ASPP (Atrous Spatial Pyramid Pooling) để khai thác đặc trưng ở nhiều tỷ lệ, sau đó dự đoán hai lớp Background và Pet.

## 2. Kiến trúc mô hình

Mô hình được cài đặt tùy chỉnh trong file `deeplabv3.py`, gồm ba thành phần chính:

- **ResNet34 Encoder:** Sử dụng trọng số ImageNet (`IMAGENET1K_V1`), điều chỉnh để đạt Output Stride = 16 và trích xuất đặc trưng đầu ra 512 channels.
- **ASPP:** Gồm 5 nhánh: Convolution 1×1, ba nhánh Atrous Convolution với dilation rates (6, 12, 18) và một nhánh Image Pooling. Đặc trưng được kết hợp và chiếu về 256 channels.
- **Segmentation Head:** Sử dụng các lớp Convolution, Batch Normalization, ReLU và Dropout để tạo logits cho 2 lớp. Kết quả được nội suy về kích thước ảnh đầu vào bằng Bilinear Interpolation.

**Kích thước đầu vào:** `[B, 3, 256, 256]`

**Kích thước đầu ra:** `[B, 2, 256, 256]`

## 3. Cấu trúc các tệp

| Tệp | Chức năng |
|---|---|
| `deeplabv3.py` | Định nghĩa kiến trúc DeepLabV3, ResNet34 Encoder, ASPP và hàm đếm tham số; có phần kiểm thử mô hình độc lập. |
| `01_e4_train.ipynb` | Kiểm tra môi trường, chuẩn bị dữ liệu và huấn luyện mô hình E4 với ba seed. |
| `02_e4_analysis.ipynb` | Tổng hợp và phân tích kết quả thực nghiệm, so sánh E0, E1 và E4 phục vụ RQ1. |
| `03_e4_pixel_analysis.ipynb` | Phân tích lỗi dự đoán theo pixel, gồm TP, TN, FP, FN và trực quan hóa kết quả. |

## 4. Cấu hình thực nghiệm

| Thành phần | Giá trị |
|---|---|
| Backbone | ResNet34 Pretrained (ImageNet1K_V1) |
| Input size | 256 × 256 |
| Số lớp đầu ra | 2 |
| Batch size | 16 |
| Epochs | 25 |
| Loss | 0.5 × Cross Entropy + 0.5 × Dice Loss |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Scheduler | CosineAnnealingLR |
| AMP | Enabled |
| Random seeds | 42, 123, 2026 |
| Tiêu chí lưu checkpoint | Best Validation mIoU |

## 5. Hướng dẫn chạy thực nghiệm

### Bước 1. Chuẩn bị môi trường

Cài đặt các thư viện cần thiết theo môi trường thực nghiệm của nhóm, bao gồm PyTorch, Torchvision, NumPy, Pandas, Pillow, Matplotlib và Weights & Biases (nếu sử dụng).

Đảm bảo các module dùng chung của dự án được chuẩn bị đầy đủ, bao gồm:

- `shared/config.py`
- `shared/dataset.py`
- `shared/preprocessing.py`
- `shared/train.py`
- `shared/evaluate.py`
- `shared/metrics.py`

### Bước 2. Kiểm tra kiến trúc mô hình

Mở Terminal tại thư mục chứa `deeplabv3.py` và chạy:

```bash
python deeplabv3.py
```

Chương trình sẽ kiểm tra:

- Kích thước đặc trưng đầu ra của Encoder.
- Kích thước đầu ra của mô hình.
- Tổng số tham số và số tham số có thể huấn luyện.
- Cấu trúc nhánh Image Pooling trong ASPP.
- Quá trình Forward và Backward.

Kết quả mong đợi với input `[2, 3, 256, 256]`:

```text
Encoder feature shape: torch.Size([2, 512, 16, 16])
Output shape: torch.Size([2, 2, 256, 256])
```

Lưu ý: Phần kiểm thử độc lập trong deeplabv3.py sử dụng pretrained=False nhằm kiểm tra cấu trúc mô hình và quá trình Forward/Backward mà không cần tải trọng số ImageNet. Trong khi đó, thực nghiệm E4 trong 01_e4_train.ipynb sử dụng pretrained=True, khởi tạo ResNet34 bằng trọng số Pretrained trên ImageNet (IMAGENET1K_V1).

### Bước 3. Huấn luyện mô hình E4

Mở notebook `01_e4_train.ipynb` và thực hiện lần lượt các cell từ trên xuống dưới.

Quy trình gồm:

1. Khởi tạo môi trường và thiết lập thiết bị huấn luyện.
2. Kết nối dữ liệu và các module dùng chung.
3. Khởi tạo mô hình DeepLabV3 với ResNet34 Pretrained.
4. Kiểm tra khả năng Forward, tính Loss và Backward.
5. Huấn luyện mô hình với ba seed: 42, 123 và 2026.
6. Lưu checkpoint và training log.
7. Tổng hợp kết quả đánh giá qua ba lần chạy.

Checkpoint tốt nhất được lựa chọn theo Validation mIoU.

### Bước 4. Phân tích kết quả thực nghiệm

Mở notebook `02_e4_analysis.ipynb` để tổng hợp và so sánh kết quả của E0, E1 và E4.

Các nội dung phân tích gồm:

- So sánh mIoU và Dice Score.
- Tổng hợp kết quả qua ba seed.
- Đối chiếu thời gian huấn luyện, tốc độ suy luận và mức sử dụng bộ nhớ.
- Trực quan hóa biểu đồ phục vụ trả lời RQ1.

Cần chuẩn bị checkpoint và kết quả thực nghiệm tương ứng của các mô hình E0, E1 và E4.

### Bước 5. Phân tích lỗi theo pixel

Mở notebook `03_e4_pixel_analysis.ipynb` để thực hiện phân tích lỗi dự đoán trên tập Test.

Các nội dung gồm:

- Tính toán TP, TN, FP và FN.
- Đánh giá IoU Pet và Dice Pet.
- Phân tích tỷ lệ dự đoán sai.
- Trực quan hóa kết quả phân đoạn và vùng lỗi.

Notebook sử dụng checkpoint và dữ liệu của các mô hình được thiết lập trong quá trình phân tích.

## 6. Kết quả đầu ra

Kết quả thực nghiệm E4 được tổng hợp và đối chiếu với E0 – Baseline CNN và E1 – U-Net Pretrained qua hai lần chạy. Các chỉ số được trình bày dưới dạng trung bình ± độ lệch chuẩn.

### 6.1. Kết quả đánh giá chất lượng phân đoạn

| Mô hình | Test mIoU | Test IoU BG | Test IoU Pet | Test Dice Pet |
|---|---:|---:|---:|---:|
| E0 – Baseline CNN | 0.8937 ± 0.0038 | 0.9108 ± 0.0030 | 0.8767 ± 0.0046 | 0.9343 ± 0.0026 |
| E1 – U-Net Pretrained | 0.9289 ± 0.0014 | 0.9405 ± 0.0013 | 0.9174 ± 0.0016 | 0.9569 ± 0.0009 |
| E4 – DeepLabV3 Pretrained | 0.9282 ± 0.0009 | 0.9399 ± 0.0008 | 0.9165 ± 0.0010 | 0.9564 ± 0.0005 |

### 6.2. Kết quả đánh giá hiệu quả tính toán

| Mô hình | Params (M) | Model Size (MB) | Inference (ms) | Peak VRAM Test (MB) | Peak VRAM Train (MB) | Training Time (phút) |
|---|---:|---:|---:|---:|---:|---:|
| E0 – Baseline CNN | 6.98 ± 0.00 | 26.69 ± 0.00 | 15.46 ± 0.04 | 1098.70 ± 0.00 | 1510.20 ± 0.17 | 23.61 ± 0.12 |
| E1 – U-Net Pretrained | 24.43 ± 0.00 | 93.34 ± 0.00 | 14.28 ± 0.03 | 1735.30 ± 0.00 | 1818.90 ± 0.00 | 22.85 ± 0.20 |
| E4 – DeepLabV3 Pretrained | 26.01 ± 0.00 | 99.38 ± 0.00 | 11.07 ± 0.01 | 894.23 ± 0.58 | 1274.40 ± 0.00 | 24.26 ± 3.00 |
