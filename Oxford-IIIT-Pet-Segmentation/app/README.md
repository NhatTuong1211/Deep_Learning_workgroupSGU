# PetSeg — Ứng dụng Phân đoạn và Tách nền Ảnh Thú cưng

Ứng dụng demo **PetSeg** xây dựng bằng **Streamlit** phục vụ trình diễn kết quả phân đoạn nhị phân (`Background` / `Pet`) và tách nền ảnh chó/mèo cho đề tài cuối kỳ môn Học sâu trên bộ dữ liệu **Oxford-IIIT Pet**.

## 1. Mô hình triển khai

- **Mô hình mặc định:** `E1 — U-Net (ResNet34 Pretrained)` (được lựa chọn dựa trên kết quả tập **Validation** cao nhất toàn nhóm: `0.9264 ± 0.0008`, hoàn toàn độc lập với tập Test).
- **Checkpoint mặc định:** `experiments/E1_UNet_Pretrained/run3_seed2026/best_model.pth` (`Seed 2026`, `Epoch 25`, `Validation mIoU = 0.927318`).
- **Hỗ trợ đối chứng trực tiếp:** Thanh Sidebar cho phép chuyển đổi giữa các mô hình thực nghiệm `E0–E4` (mỗi mô hình nạp đúng checkpoint đạt `Validation mIoU` cao nhất của mô hình đó và được lưu đệm bằng `@st.cache_resource`).
- Ứng dụng đọc trọng số từ `experiments/`. Khi thiếu checkpoint ở đó, ứng dụng tìm `app/checkpoints/e1_best_model.pth` (tương tự cho E0, E2, E3, E4) hoặc `app/checkpoints/best_model.pth` cho E1. Hãy dùng đúng seed ghi trong `MODEL_REGISTRY`.
- Khi chuyển sang máy khác, giữ cấu trúc repo gồm `app/`, `shared/`, `members/TV2_HaiYen/code/`, `members/TV3_PhuongUyen/code/` và các checkpoint cần dùng.

## 2. Cấu trúc thư mục `app/`

```text
app/
├── app.py              # Giao diện chính và luồng điều khiển Streamlit (TV4 - Nhật Tường)
├── model_loader.py     # Khởi tạo kiến trúc, định vị và nạp checkpoint (TV3 - Phương Uyên)
├── inference.py        # Lấy mask từ kết quả suy luận chung (TV3 - Phương Uyên)
├── visualization.py    # Tạo ảnh Mask, ảnh Overlay và ảnh RGBA tách nền (TV4 - Nhật Tường)
├── utils.py            # Kiểm tra định dạng file, xử lý EXIF và xuất PNG bytes (TV4 - Nhật Tường)
├── requirements.txt    # Danh sách thư viện tối thiểu cho inference và giao diện
└── README.md           # Hướng dẫn cài đặt, khởi chạy và kịch bản demo
```

### Kết nối backend và giao diện

`shared/inference.py` nạp E0–E4, chuẩn hóa ảnh theo ImageNet ở 256 × 256 và nội suy xác suất về kích thước gốc. Hàm `predict(model, image)` trả về `mask`, `prob_pet` và `pet_ratio`. Giao diện gọi `app.inference.predict(model, image, device)` để nhận riêng mask nhị phân. Hàm hai tham số trong `app.inference` vẫn trả về đầy đủ ba trường cho code cũ.

## 3. Hướng dẫn cài đặt và khởi chạy

Dùng Python 3.10 trở lên. Mở terminal trong thư mục `Oxford-IIIT-Pet-Segmentation/` và chạy hai lệnh sau.

```bash
# 1. Cài đặt các thư viện cần thiết cho ứng dụng
python -m pip install -r app/requirements.txt

# 2. Khởi chạy ứng dụng Streamlit
python -m streamlit run app/app.py
```

Sau khi chạy lệnh, mở trình duyệt tại địa chỉ mặc định `http://localhost:8501`.

## 4. Kịch bản sử dụng và kiểm thử

1. Tải ảnh chó hoặc mèo từ máy tính (hỗ trợ `.jpg`, `.jpeg`, `.png`, `.webp`).
2. Quan sát 4 khung kết quả cố định:
   - **Ảnh gốc:** Ảnh RGB đã chuẩn hóa chiều xoay EXIF.
   - **Segmentation Mask:** Vùng trắng (`1`) là thú cưng, vùng đen (`0`) là nền.
   - **Ảnh Overlay:** Vùng dự đoán thú cưng phủ màu nổi bật trên ảnh gốc.
   - **Ảnh tách nền:** Ảnh `RGBA` giữ nguyên vùng thú cưng (`Alpha = 255`) và làm trong suốt vùng nền (`Alpha = 0`).
3. Nhấn **Tải ảnh PNG nền trong suốt** để lưu kết quả tách nền về máy.
4. Đổi mô hình ở thanh bên để so sánh trên cùng một ảnh. Kiểm tra tên mô hình trong tên file tải xuống.
5. **Các nhóm ảnh khuyến nghị khi trình diễn**
   - Chó và mèo với nền đơn giản.
   - Chó/mèo với nền phức tạp hoặc nhiều vật thể xung quanh.
   - Giống chó/mèo lông dài để quan sát chất lượng vùng biên.
   - Thú cưng chiếm tỷ lệ diện tích nhỏ hoặc ảnh có kích thước/tỷ lệ khung hình lớn.
   - Ảnh chụp chó/mèo thực tế bên ngoài bộ dữ liệu Oxford-IIIT Pet.

## 5. Giới hạn ứng dụng

- Mô hình được huấn luyện chuyên biệt cho bài toán phân đoạn nhị phân **chó và mèo** ở độ phân giải đầu vào `256 × 256` rồi nội suy xác suất về kích thước gốc, do đó chi tiết sợi lông mảnh trên ảnh độ phân giải rất cao hoặc các loài động vật khác ngoài chó/mèo có thể không được phân đoạn chính xác hoàn toàn.
