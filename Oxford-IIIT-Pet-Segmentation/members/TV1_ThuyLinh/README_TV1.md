# TV1 — Phân tích Dữ liệu (EDA), Tiền xử lý & Bàn giao Splits

* **Người phụ trách:** Thành viên 1 (TV1 — Thùy Linh)

* **Bài toán:** Phân đoạn ngữ nghĩa thú cưng nhị phân (`Pet = 1`, `Background = 0`) trên bộ dữ liệu **Oxford-IIIT Pet** (`37` giống: `25` giống chó, `12` giống mèo).

* **Trạng thái bàn giao:** Hoàn tất 8 công việc chuẩn hóa (`P001–P008`) và 4 thử nghiệm định lượng kiểm chứng (`R1–R6` trên Weights & Biases).

## 1. Cấu trúc thư mục & Tệp bàn giao

```
Oxford-IIIT-Pet-Segmentation/
├── data/
│   ├── raw/                              # Dữ liệu gốc Oxford-IIIT Pet (7.390 mẫu trimap / 7.393 ảnh)
│   └── splits/                           # [KHÓA BÀN GIAO] Bộ chia chuẩn & cấu hình dùng chung
│       ├── train.csv                     # 5.134 mẫu (69,96%) — 5 cột: stem, breed, species, image_path, trimap_path
│       ├── val.csv                       # 1.097 mẫu (14,95%)
│       ├── test.csv                      # 1.099 mẫu (14,98%)
│       ├── train.txt / val.txt / test.txt
│       ├── excluded.txt                  # 60 mẫu loại trừ (42 trimap lỗi đọc/rỗng + 18 bản sao trùng MD5)
│       ├── split_config.json             # Cấu hình gốc đã khóa (seed, img_size, mean/std, border_policy, aug)
│       └── split_manifest.json           # Bảng kiểm kê số lượng & mã băm SHA-256 của toàn bộ tệp split
├── shared/
│   └── split_config.json                 # Bản đồng bộ cấu hình cho TV2–TV4 
├── notebooks/
│   └── eda.ipynb                         # Notebook thực nghiệm & kiểm chứng đầy đủ (Cell 0 → Cell 7)
├── members/TV1_ThuyLinh/
│   ├── README.md                         # Tài liệu hướng dẫn & tổng hợp bàn giao 
│   ├── code/
│   │   ├── split_data.py                 # Script tạo & kiểm tra tính toàn vẹn bộ chia 70/15/15
│   │   ├── preprocessing.py              # Quy tắc giải mã Trimap & biến đổi đồng bộ ảnh–mask
│   │   └── dataset.py                    # Lớp OxfordPetSegmentationDataset & build_dataloaders()
│   └── report/
│       ├── TV1_Data_Log.xlsx             # Nhật ký tự động các chỉ số & checklist bàn giao
│       └── *.png                         # Biểu đồ thống kê, minh họa tiền xử lý & 4 thử nghiệm kiểm chứng
└── results/csv/                          # Các bảng số liệu chi tiết phục vụ viết báo cáo Chương 3

```

## 2. Quy ước kỹ thuật & Tham số đã khóa (`split_config.json`)

| Tham số | Giá trị khóa | Ý nghĩa & Ràng buộc | 
| ----- | ----- | ----- | 
| `seed` | `42` | Hạt giống cố định cho chia tập phân tầng và kiểm chứng | 
| `img_size` | `[256, 256]` | Ảnh dùng nội suy `BILINEAR`, Mask dùng `NEAREST` | 
| `split_ratio` | `0.70 / 0.15 / 0.15` | Chia phân tầng (`Stratified`) theo từng giống trong `37` lớp (`species_breed`) | 
| `border_policy` | `"border_as_pet"` | Giải mã Trimap (`1: Pet`, `2: Background`, `3: Border`) $\rightarrow$ `{1, 3} \mapsto 1$, `{2} \\mapsto 0\` | 
| `mean` / `std` | ImageNet (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) | Chuẩn hóa tensor ảnh đầu vào (`float32`), mask giữ kiểu `int64` | 
| `augmentation` | `hflip_p=0.5`, `rotate_deg=15`, `color_jitter=0.2` | Chỉ áp dụng trên tập `train`; `val` và `test` chỉ resize + chuẩn hóa | 

## 3. Tóm tắt kết quả làm sạch & 4 thử nghiệm kiểm chứng

1. **Làm sạch & Lọc trùng (`P002`, `Thử nghiệm 1`):**

   * Từ `7.390` mẫu có đủ cặp `(ảnh, trimap)`, loại bỏ `42` mẫu trimap hỏng/toàn nền và `18` bản sao trùng nội dung tuyệt đối (`MD5`), giữ lại **`7.330` mẫu sạch** (`37` giống đầy đủ).

2. **Chốt quy tắc vùng biên (`P003`, `Thử nghiệm 2 — Gate 1`):**

   * So sánh định lượng giữa phương án `(a) border_as_pet` và `(b) border_as_bg`: chuyển lớp biên (`nhãn 3`) sang nền làm mất trung bình `27,824%` diện tích thú cưng mỗi ảnh (tương ứng `10,164%` tổng pixel ảnh) và phát sinh hốc khép kín nhân tạo trên đối tượng. Chốt phương án **`border_as_pet`**.

3. **Kiểm chứng đồng bộ tiền xử lý & tăng cường dữ liệu (`P004`, `Thử nghiệm 3`):**

   * Kiểm tra xoay `±15°` trên `500` mẫu (`1.000` lượt xoay bằng `NEAREST`, `fill=0`): tỷ lệ cắt mất diện tích thú cưng trung bình thấp (`0,774%`, `P95 = 3,365%`), tập nhãn mask sau biến đổi bảo toàn tuyệt đối `{0, 1}`.

4. **Chia tập & Kiểm tra rò rỉ dữ liệu (`P005`, `Thử nghiệm 4`):**

   * Tổng `7.330` mẫu chia thành **`5.134` Train / `1.097` Val / `1.099` Test** (`overlap = 0` về tên tệp và mã `MD5`; cả `37` giống có mặt đầy đủ trong cả 3 tập).

   * Kiểm tra gần trùng ở kích thước `32×32` (`MAE_32x32 < 0,2`) ghi nhận `8` cặp cùng kích thước nằm khác tập (`4` cặp `Train–Val` và `4` cặp `Train–Test`, chiếm `0,36%` mỗi tập đánh giá). Đối chiếu trực quan (`exp4_cross_split_near_duplicates.png`) cho thấy đây là cùng một ảnh gốc bị nén JPEG nhẹ trong bộ dữ liệu nguyên bản; nhóm giữ nguyên bộ chia đã khóa để đảm bảo tính nhất quán thực nghiệm giữa các thành viên.

## 4. Hướng dẫn tích hợp dành cho TV2, TV3, TV4

Thành viên phụ trách mô hình (U-Net, SegNet, ResNet-UNet, đánh giá & trực quan hóa) nạp trực tiếp `DataLoader` chuẩn từ `members/TV1_ThuyLinh/code/dataset.py` mà không cần viết lại bước đọc CSV hay giải mã Trimap:

```
import sys
sys.path.insert(0, "members/TV1_ThuyLinh/code")

from dataset import build_dataloaders

train_loader, val_loader, test_loader = build_dataloaders(
    splits_dir="data/splits",
    config_path="shared/split_config.json",
    batch_size=16,
    num_workers=2,
)

# Kiểm tra kích thước một batch:
# images: torch.Size([16, 3, 256, 256]), dtype=torch.float32
# masks : torch.Size([16, 256, 256]),    dtype=torch.int64, giá trị {0, 1}
images, masks = next(iter(train_loader))

```

### Quy ước phối hợp & Tái lập kiểm tra

* **Không chỉnh sửa** các tệp trong `data/splits/` hoặc `shared/split_config.json` khi đang chạy thực nghiệm huấn luyện.

* Để kiểm tra lại tính toàn vẹn của bộ chia mà không ghi đè tệp hiện có, chạy lệnh:

  ```
  python members/TV1_ThuyLinh/code/split_data.py --verify-only
  
  ```