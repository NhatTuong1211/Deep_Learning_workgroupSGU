# TRAINING HANDOVER
## DỰ ÁN NHẬN DIỆN CẢM XÚC KHUÔN MẶT FER2013 BẰNG CNN

## 1. THÔNG TIN CHUNG

- Người phụ trách: Phạm Ngọc Phương Uyên – Training.
- Nhiệm vụ: Xây dựng quy trình huấn luyện, đánh giá trên Validation, thực hiện thực nghiệm và lựa chọn checkpoint tốt nhất.
- Dataset: FER2013.
- Mô hình: FER2013CNN.
- Phiên bản mô hình: v1.0.
- Framework: PyTorch.
- Thiết bị huấn luyện: CPU.
- Kích thước ảnh đầu vào: 48 × 48 pixels.
- Số kênh ảnh: 1 (Grayscale).
- Số lớp cảm xúc: 7.
- Random seed: 42.

## 2. CẤU HÌNH HUẤN LUYỆN BASELINE E01

Baseline E01 được huấn luyện trong 30 epoch với cấu hình:

| Tham số | Giá trị |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Weight decay | 0.0001 |
| Loss function | CrossEntropyLoss |
| Scheduler | ReduceLROnPlateau |
| Scheduler patience | 3 |
| Scheduler factor | 0.5 |
| Data augmentation | Bật |
| Số epoch | 30 |
| Random seed | 42 |
| Device | CPU |

### Kết quả huấn luyện E01

| Chỉ số | Kết quả |
|---|---:|
| Best epoch | 28 |
| Train Loss | 1.0207 |
| Train Accuracy | 61.61% |
| Validation Loss | 1.0103 |
| Validation Accuracy | 62.86% |

Checkpoint tốt nhất được lưu tại epoch 28 dựa trên Validation Accuracy.

**Lưu ý:** Tập Test không được sử dụng để lựa chọn checkpoint hoặc điều chỉnh siêu tham số.

## 3. KẾT QUẢ CÁC THỰC NGHIỆM E01–E06

| ID | Nội dung thực nghiệm | Epoch | Best Validation Accuracy |
|---|---|---:|---:|
| E01 | Baseline – Adam | 30 | 62.86% |
| E02 | Thay đổi Optimizer sang SGD | 5 | 33.05% |
| E03 | Learning Rate = 0.0005 | 5 | 49.93% |
| E04 | Batch Size = 32 | 5 | 45.05% |
| E05 | Thay đổi Dropout Profile | 5 | 35.16% |
| E06 | Tắt Data Augmentation | 5 | 48.68% |

### Nhận xét về thực nghiệm

- E01 là thực nghiệm Baseline được huấn luyện đầy đủ 30 epoch.
- E02–E06 là các thực nghiệm sàng lọc, mỗi thực nghiệm được huấn luyện 5 epoch.
- Các thực nghiệm E02–E06 nhằm quan sát xu hướng ban đầu khi thay đổi từng nhóm cấu hình.
- Do số epoch không đồng nhất, kết quả không đủ cơ sở để kết luận tuyệt đối về cấu hình tối ưu giữa tất cả các thực nghiệm.
- E07 không được triển khai do giới hạn thời gian và tài nguyên tính toán.

## 4. CHECKPOINT VÀ CẤU HÌNH MÔ HÌNH

Checkpoint được bàn giao:

`checkpoints/best_model.pth`

File cấu hình:

`checkpoints/best_config.json`

Thông tin checkpoint:

- Experiment ID: E01.
- Model version: v1.0.
- Best epoch: 28.
- Best Validation Accuracy: 62.86%.

Checkpoint bao gồm:
- Model state dictionary.
- Optimizer state dictionary.
- Epoch tốt nhất.
- Best Validation Accuracy.
- Training configuration.

File `best_config.json` cung cấp:
- Model configuration.
- Training configuration.
- Checkpoint path.
- Best epoch và Validation Accuracy.
- Class mapping.
- Input format.

## 5. ÁNH XẠ NHÃN CẢM XÚC

| Label | Emotion |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

Đầu ra mô hình gồm 7 giá trị logits tương ứng với 7 lớp cảm xúc trên.

## 6. LỊCH SỬ HUẤN LUYỆN VÀ BIỂU ĐỒ

Các tệp kết quả đã được lưu:

| Tệp | Nội dung |
|---|---|
| `results/training/training_history.csv` | Lịch sử huấn luyện E01 qua 30 epoch |
| `results/training/plots/loss_curve.png` | Biểu đồ Loss |
| `results/training/plots/accuracy_curve.png` | Biểu đồ Accuracy |
| `results/training/plots/experiment_comparison.png` | Biểu đồ so sánh E01–E06 |

Nhật ký thực nghiệm:

- `experiments/experiment_log.csv`
- `experiments/experiment_summary.csv`

Các thư mục thực nghiệm E02–E06 chứa cấu hình, checkpoint và lịch sử huấn luyện tương ứng.

## 7. HƯỚNG DẪN NẠP CHECKPOINT

TV4 thực hiện từ thư mục gốc dự án.

```python
import torch
from src.models.cnn_model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "checkpoints/best_model.pth",
    map_location=device,
    weights_only=False
)

model = build_model()
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Checkpoint loaded successfully")
print("Best epoch:", checkpoint["epoch"])
print("Best validation accuracy:", checkpoint["best_val_accuracy"])
```

Thông tin đầu vào:
- Tensor có dạng `[batch_size, 1, 48, 48]`.
- Kiểu dữ liệu ảnh: float32.
- Mô hình trả về logits có dạng `[batch_size, 7]`.

Lưu ý:
- Phải sử dụng đúng quy trình tiền xử lý ảnh của DataLoader trong dự án.
- Không tự ý thay đổi thứ tự ánh xạ nhãn.
- Không áp dụng Softmax trước khi sử dụng CrossEntropyLoss trong quá trình đánh giá.
- Khi dự đoán nhãn, có thể sử dụng `argmax(dim=1)` trên logits.

## 8. KẾT LUẬN

Hoàn thành quy trình huấn luyện Baseline E01 trong 30 epoch, triển khai các thực nghiệm sàng lọc E02–E06, lưu checkpoint tốt nhất theo Validation Accuracy và tổng hợp các kết quả huấn luyện.