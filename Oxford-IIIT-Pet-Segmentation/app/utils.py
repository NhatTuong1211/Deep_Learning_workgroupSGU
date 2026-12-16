"""Frontend - Các hàm tiện ích kiểm tra file upload và xuất dữ liệu PNG (TV4 - Nhật Tường)."""
from __future__ import annotations

import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _decode_fallback_opencv(raw_bytes: bytes) -> Image.Image | None:
    """Fallback giải mã bằng OpenCV cho một số ảnh JPEG thiếu chuẩn stream (ví dụ Persian_58.jpg)."""
    try:
        import cv2
    except ImportError:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def validate_and_load_image(uploaded_file) -> Image.Image:
    """Kiểm tra tính hợp lệ của file tải lên, chuẩn hóa chiều xoay EXIF và trả về ảnh RGB."""
    if uploaded_file is None:
        raise ValueError("Chưa có tệp ảnh nào được tải lên.")

    filename = getattr(uploaded_file, "name", "")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS))
        raise ValueError(f"Định dạng '{ext or 'không xác định'}' không được hỗ trợ. Vui lòng chọn ảnh {allowed_str}.")

    uploaded_file.seek(0)
    raw_bytes = uploaded_file.read()

    rgb_img: Image.Image | None = None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw_img:
            raw_img.load()
            oriented_img = ImageOps.exif_transpose(raw_img)
            rgb_img = oriented_img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError):
        rgb_img = _decode_fallback_opencv(raw_bytes)

    if rgb_img is None:
        raise ValueError("Tệp tải lên bị lỗi hoặc không phải là tệp hình ảnh hợp lệ.")

    w, h = rgb_img.size
    if w < 16 or h < 16:
        raise ValueError(f"Kích thước ảnh quá nhỏ ({w}×{h} px). Vui lòng tải ảnh từ 16×16 px trở lên.")

    return rgb_img


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Mã hóa ảnh PIL (RGB/L/RGBA) sang mảng byte PNG không mất dữ liệu."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def build_cutout_filename(original_name: str, arch: str = "E1") -> str:
    """Tạo tên file PNG xuất ra dựa trên tên ảnh gốc."""
    stem = Path(original_name).stem or "pet"
    return f"{stem}_petseg_{arch.lower()}.png"
