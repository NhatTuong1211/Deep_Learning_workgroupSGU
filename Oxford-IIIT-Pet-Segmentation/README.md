# PHÂN ĐOẠN ẢNH THÚ CƯNG TRÊN BỘ DỮ LIỆU OXFORD-IIIT

## 1\. Giới thiệu

Dự án xây dựng và so sánh các mô hình phân đoạn ảnh chó/mèo theo hướng phân đoạn nhị phân:

* `0` — Background (nền).
* `1` — Pet (thú cưng).

Đầu vào là ảnh RGB; đầu ra là mặt nạ phân đoạn (segmentation mask) gồm hai lớp. Ngoài đánh giá định lượng, dự án còn phân tích khả năng tái tạo vùng đối tượng, chất lượng biên, tốc độ hội tụ và hiệu quả tính toán. Một ứng dụng Streamlit được xây dựng để tải ảnh lên, xem kết quả phân đoạn và xuất ảnh thú cưng với nền trong suốt.

## 2\. Mục tiêu và câu hỏi nghiên cứu

* **RQ1 – So sánh kiến trúc:** So sánh mô hình Baseline CNN, U-Net với encoder ResNet34 pretrained và DeepLabV3 với ResNet34 pretrained.
* **RQ2 – Skip Connections:** Đánh giá ảnh hưởng của Skip Connections thông qua so sánh U-Net đầy đủ với biến thể loại bỏ Skip Connections.
* **RQ3 – Pretrained Encoder:** Đánh giá ảnh hưởng của khởi tạo encoder bằng trọng số ImageNet so với khởi tạo ngẫu nhiên.

## 3\. Bộ dữ liệu và tiền xử lý

**Oxford-IIIT Pet** gồm ảnh chó/mèo thuộc 37 giống và annotation dạng trimap. Trong dự án, nhãn được chuyển thành hai lớp `Background` và `Pet` theo chính sách biên được thống nhất: gộp nhãn biên (trimap label 3) vào lớp Pet.

|Hạng mục|Thiết lập|
|-|-|
|Tổng số mẫu hợp lệ|7.349|
|Train|5.144 (70%)|
|Validation|1.102 (15%)|
|Test|1.103 (15%)|
|Mẫu bị loại|41|
|Kích thước đầu vào|256 × 256|
|Phân tầng khi chia tập|37 giống chó/mèo|
|Seed chia dữ liệu|42|
|Chuẩn hóa ảnh|ImageNet mean/std|

Các tệp split được lưu tại `data/splits/`. Ảnh và annotation gốc không được nhúng trong repository; người dùng cần chuẩn bị dữ liệu theo cấu trúc mà `shared/preprocessing.py` và `shared/dataset.py` hỗ trợ. Xem `data/splits/split\_config.json` để biết metadata và cấu hình chia tập.

## 4\. Các mô hình và thiết kế thực nghiệm

|Mã|Mô hình|Thay đổi chính|Vai trò|
|-|-|-|-|
|E0|Baseline CNN Encoder–Decoder|Encoder–decoder CNN cơ sở, khởi tạo ngẫu nhiên|Baseline cho RQ1|
|E1|U-Net + ResNet34 Pretrained|U-Net đầy đủ, 4 nhánh skip, encoder pretrained ImageNet|Mô hình tham chiếu|
|E2|U-Net No-Skip|Loại bỏ Skip Connections so với E1|Ablation cho RQ2|
|E3|U-Net + ResNet34 Random|Giữ U-Net và Skip Connections, encoder khởi tạo ngẫu nhiên|Ablation cho RQ3|
|E4|DeepLabV3 + ResNet34 Pretrained|Encoder ResNet34 pretrained kết hợp ASPP|So sánh kiến trúc cho RQ1|

### Cấu hình huấn luyện chung

* Input: `256 × 256`, 3 kênh RGB; output: 2 lớp.
* Batch size: `16`; số epoch tối đa: `25`.
* Loss: `0.5 × Cross Entropy + 0.5 × Dice Loss`.
* Optimizer: `AdamW`, learning rate `1e-3`, weight decay `1e-4`.
* Scheduler: `CosineAnnealingLR`, `eta\_min = 1e-6`.
* Mixed precision (AMP): bật theo cấu hình.
* Ba random seed: `42`, `123`, `2026`.
* Checkpoint được lựa chọn theo **Validation mIoU**, không lựa chọn theo Test.

## 5\. Kết quả tổng hợp

Bảng dưới đây trích từ `results/csv/all\_models\_summary.csv`; các chỉ số chất lượng là **Mean ± Std trên tập Test qua 3 seed**.

|Mô hình|Test mIoU|Test Dice (Pet)|
|-|-:|-:|
|E0 – Baseline CNN|0.8937 ± 0.0038|0.9343 ± 0.0026|
|E1 – U-Net Pretrained|**0.9289 ± 0.0014**|**0.9569 ± 0.0009**|
|E2 – U-Net No-Skip|0.9266 ± 0.0008|0.9553 ± 0.0005|
|E3 – U-Net Random Encoder|0.8966 ± 0.0020|0.9362 ± 0.0013|
|E4 – DeepLabV3|0.9282 ± 0.0009|0.9564 ± 0.0005|

Theo kết quả tổng hợp hiện có, E1 đạt Test mIoU và Test Dice trung bình cao nhất trong năm mô hình. Việc chọn mô hình triển khai trong ứng dụng được cấu hình riêng theo **Validation mIoU** trong `app/model\_loader.py`, tránh dùng tập Test để lựa chọn mô hình.

Các bảng CSV, JSON và biểu đồ phân tích được lưu trong `experiments/` và `results/`.

## 6\. Cấu trúc repository

```text
Oxford-IIIT-Pet-Segmentation/
├── app/                         # Ứng dụng demo Streamlit
│   ├── app.py
│   ├── model\_loader.py
│   ├── inference.py
│   ├── utils.py
│   ├── visualization.py
│   ├── README.md
│   └── requirements.txt
├── data/
│   ├── raw/                     # Dữ liệu gốc (người dùng tự chuẩn bị)
│   ├── processed/               # Dữ liệu đã xử lý (nếu có)
│   └── splits/                  # CSV/TXT và cấu hình train/val/test
├── docs/
│   ├── poster/
│   ├── report/
│   └── slides/
├── experiments/
│   ├── E0\_Baseline/
│   ├── E1\_UNet\_Pretrained/
│   ├── E2\_UNet\_NoSkip/
│   ├── E3\_UNet\_Random/
│   └── E4\_DeepLabV3/
├── members/
│   ├── TV1\_ThuyLinh/
│   ├── TV2\_HaiYen/
│   ├── TV3\_PhuongUyen/
│   ├── TV4\_NhatTuong/
│   └── TV5\_ThuHien/
├── results/
│   ├── csv/
│   ├── figures/
│   └── predictions/
├── shared/                      # Pipeline và module dùng chung
│   ├── config.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── split\_data.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
├── PROJECT\_MANAGEMENT.md
├── README.md
└── requirements.txt
```

## 7\. Cài đặt môi trường

### 7.1. Yêu cầu

* Python **3.10 trở lên**.
* Git (nếu clone repository).
* Có GPU tương thích sẽ giúp tăng tốc huấn luyện; vẫn có thể chạy suy luận trên CPU.
* Kết nối Internet cần thiết khi tải bộ dữ liệu, tải trọng số pretrained lần đầu hoặc sử dụng Weights \& Biases.

### 7.2. Tạo môi trường ảo

```bash
# Tạo môi trường
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# Windows CMD
.venv\\Scripts\\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### 7.3. Cài đặt PyTorch và các thư viện

Cài `torch` và `torchvision` theo hướng dẫn chính thức phù hợp với hệ điều hành và phần cứng của máy tại https://pytorch.org/get-started/locally/.

Sau đó cài các thư viện còn lại:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Lưu ý GPU:** Không nên dùng một cấu hình PyTorch CUDA chung cho mọi máy. Bản PyTorch phải tương thích với thiết bị (NVIDIA CUDA, Apple MPS hoặc CPU). Nếu đã cài bản PyTorch phù hợp, kiểm tra thiết bị bằng:

```bash
python -c "import torch; print('PyTorch:', torch.\_\_version\_\_); print('CUDA:', torch.cuda.is\_available()); print('MPS:', hasattr(torch.backends, 'mps') and torch.backends.mps.is\_available()); print('XPU:', hasattr(torch, 'xpu') and torch.xpu.is\_available())"
```

`requirements.txt` khai báo các thư viện Python của dự án; việc cài PyTorch theo hướng dẫn chính thức trước giúp tránh pip tự thay thế bản build GPU đang hoạt động bằng bản không phù hợp.

## 8\. Chạy ứng dụng Streamlit

Từ thư mục gốc repository:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Mở địa chỉ được Streamlit hiển thị (mặc định `http://localhost:8501`).

Ứng dụng cho phép tải ảnh JPG/JPEG/PNG/WebP, chọn mô hình E0–E4, xem ảnh gốc, segmentation mask, overlay và ảnh tách nền, sau đó tải kết quả PNG nền trong suốt.

**Checkpoint cần có:** `app/model\_loader.py` tham chiếu các file `best\_model.pth` trong các thư mục `experiments/E\*\_\*/run\*\_seed\*/`. Nếu các checkpoint không có trong bản clone/tải xuống, cần bổ sung đúng checkpoint tương ứng trước khi chạy app. Không đổi tên hoặc đặt nhầm checkpoint giữa các kiến trúc.

## 9\. Huấn luyện và đánh giá

Các notebook thực nghiệm được lưu theo thành viên:

* E0 và E1: `members/TV2\_HaiYen/notebooks/`
* E2: `members/TV4\_NhatTuong/notebooks/`
* E3: `members/TV5\_ThuHien/notebooks/`
* E4: `members/TV3\_PhuongUyen/notebooks/`

Pipeline dùng chung nằm trong `shared/`. Trước khi chạy notebook huấn luyện, cần chuẩn bị dữ liệu gốc đúng cấu trúc, kiểm tra đường dẫn dữ liệu và cài đủ thư viện. Kết quả thực nghiệm được ghi vào `experiments/` và các bảng/biểu đồ tổng hợp trong `results/`.

Một số notebook phân tích bổ sung có thể cần các thư viện chuyên biệt (ví dụ `segmentation-models-pytorch` trong script phân tích của TV5). Các thư viện này đã được liệt kê trong `requirements.txt`.

## 10\. Theo dõi thí nghiệm

Dự án sử dụng **Weights \& Biases (W\&B)** để theo dõi quá trình huấn luyện/đánh giá. Để đồng bộ log lên tài khoản W\&B:

```bash
wandb login
```

Có thể bỏ qua bước này nếu chỉ chạy các phần không gọi W\&B hoặc điều chỉnh cấu hình/script tương ứng. Không đưa API key hay thông tin đăng nhập vào repository.

## 11\. Tài liệu

* Báo cáo: `docs/report/`
* Slide thuyết trình: `docs/slides/`
* Poster: `docs/poster/`
* Phân công và quản lý dự án: `PROJECT\_MANAGEMENT.md`
* Hướng dẫn ứng dụng: `app/README.md`
* Hướng dẫn từng thực nghiệm: README trong từng thư mục `experiments/`

## 12\. Giới hạn

* Mô hình được huấn luyện cho phân đoạn nhị phân chó/mèo, không đảm bảo hoạt động tốt với các loài khác.
* Ảnh đầu vào được resize về `256 × 256` trước suy luận, chi tiết nhỏ và vùng lông mảnh có thể bị ảnh hưởng.
* Kết quả phụ thuộc dữ liệu, tiền xử lý, checkpoint và môi trường phần cứng.
* Dữ liệu gốc và checkpoint có dung lượng lớn có thể được quản lý riêng, không nhất thiết lưu trực tiếp trong Git repository.

