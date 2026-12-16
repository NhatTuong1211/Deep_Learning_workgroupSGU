"""Frontend - Giao diện ứng dụng Streamlit PetSeg (TV4 - Nhật Tường).

Chạy từ thư mục gốc Oxford-IIIT-Pet-Segmentation:
    streamlit run app/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import streamlit as st

# Streamlit đặt thư mục app/ lên đầu đường dẫn tìm module khi chạy app/app.py.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

from app.model_loader import (
    DEFAULT_ARCH,
    MODEL_REGISTRY,
    get_default_device,
    load_model,
    resolve_checkpoint_path,
)
from app.inference import predict
from app.utils import build_cutout_filename, image_to_png_bytes, validate_and_load_image
from app.visualization import create_mask_image, create_overlay_image, create_transparent_cutout

st.set_page_config(
    page_title="Phân đoạn & Tách nền Ảnh Thú cưng",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_cached_model(arch: str):
    """Nạp mô hình và checkpoint một lần duy nhất vào bộ nhớ cho mỗi kiến trúc."""
    dev = get_default_device()
    ckpt_path = resolve_checkpoint_path(arch=arch)
    model = load_model(checkpoint_path=ckpt_path, device=dev, arch=arch)
    return model, dev, ckpt_path


def main() -> None:
    # --- Sidebar: Lựa chọn mô hình (Mặc định E1 - thắng Validation) ---
    with st.sidebar:
        st.header("Cấu hình mô hình")
        arch_keys = list(MODEL_REGISTRY.keys())
        selected_arch = st.selectbox(
            "Mô hình suy luận",
            options=arch_keys,
            index=arch_keys.index(DEFAULT_ARCH),
            format_func=lambda k: str(MODEL_REGISTRY[k]["label"]),
        )
        info = MODEL_REGISTRY[selected_arch]
        st.caption(
            f"**Checkpoint:** Seed {info['seed']} · Epoch {info['epoch']}  \n"
            f"**Validation mIoU:** `{info['val_miou']:.4f}`  \n"
            f"**Đầu vào chuẩn hóa:** `256 × 256` (ImageNet)"
        )

    # --- Tiêu đề & Hướng dẫn ngắn ---
    st.title("Phân đoạn và Tách nền Ảnh Thú cưng")
    st.write(
        "Tải lên một ảnh chó hoặc mèo (`JPG`, `JPEG`, `PNG`, `WebP`) để phân đoạn vùng thú cưng "
        "và xuất ảnh tách nền định dạng `PNG` trong suốt."
    )

    # --- Ô Upload duy nhất ---
    uploaded_file = st.file_uploader(
        "Chọn tệp ảnh từ máy tính",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        return

    # 1. Kiểm tra và đọc ảnh gốc
    try:
        image_rgb = validate_and_load_image(uploaded_file)
    except ValueError as err:
        st.error(str(err))
        return

    # 2. Nạp mô hình (đã cache) và chạy inference
    try:
        with st.spinner(f"Đang phân đoạn ảnh bằng mô hình {selected_arch}..."):
            model, device, ckpt_path = get_cached_model(selected_arch)
            t0 = time.perf_counter()
            mask = predict(model, image_rgb, device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
    except FileNotFoundError as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Đã xảy ra lỗi trong quá trình suy luận: {err}")
        return

    # 3. Tạo các ảnh kết quả trực quan hóa
    try:
        mask_img = create_mask_image(mask)
        overlay_img = create_overlay_image(image_rgb, mask)
        cutout_rgba = create_transparent_cutout(image_rgb, mask)
        png_bytes = image_to_png_bytes(cutout_rgba)
    except Exception as err:
        st.error(f"Lỗi khi tạo ảnh kết quả: {err}")
        return

    orig_w, orig_h = image_rgb.size
    pet_ratio_pct = float((mask == 1).mean()) * 100.0

    st.caption(
        f"**Tệp:** `{uploaded_file.name}` · "
        f"**Kích thước:** `{orig_w} × {orig_h} px` · "
        f"**Diện tích thú cưng:** `{pet_ratio_pct:.1f}%` · "
        f"**Thời gian suy luận:** `{latency_ms:.1f} ms` (`{device.type.upper()}`) · "
        f"**Trọng số:** `{selected_arch}/{ckpt_path.parent.name}/{ckpt_path.name}`"
    )

    # 4. Hiển thị cố định 4 khung kết quả theo đúng đặc tả Mục 5
    # Lưu ý: chỉ định output_format="PNG" giữ sắc nét vùng biên (không bị nhiễu nén JPEG)
    # và tránh lỗi xung đột phiên bản libjpeg (80 vs 90) trên Anaconda macOS.
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("##### 1. Ảnh gốc")
        st.image(image_rgb, output_format="PNG", width="stretch")
    with col2:
        st.markdown("##### 2. Segmentation Mask")
        st.image(mask_img, output_format="PNG", width="stretch")
    with col3:
        st.markdown("##### 3. Ảnh Overlay")
        st.image(overlay_img, output_format="PNG", width="stretch")
    with col4:
        st.markdown("##### 4. Ảnh tách nền")
        st.image(cutout_rgba, output_format="PNG", width="stretch")

    # 5. Nút tải ảnh PNG nền trong suốt
    download_name = build_cutout_filename(uploaded_file.name, arch=selected_arch)
    st.download_button(
        label="Tải ảnh PNG nền trong suốt",
        data=png_bytes,
        file_name=download_name,
        mime="image/png",
        on_click="ignore",
        type="primary",
    )


if __name__ == "__main__":
    main()
