"""Frontend - Trực quan hóa mask phân đoạn, ảnh overlay và ảnh tách nền RGBA (TV4 - Nhật Tường)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def _validate_alignment(image_rgb: Image.Image, mask: np.ndarray) -> None:
    w, h = image_rgb.size
    if mask.ndim != 2 or mask.shape != (h, w):
        raise ValueError(
            f"Kích thước mask {mask.shape} không khớp với kích thước ảnh gốc ({h}, {w})."
        )


def create_mask_image(mask: np.ndarray) -> Image.Image:
    """Chuyển mask nhị phân {0: Background, 1: Pet} sang ảnh hiển thị đen/trắng {0, 255}."""
    if mask.ndim != 2:
        raise ValueError(f"Mask phải là mảng 2 chiều, nhận được shape={mask.shape}.")
    vis = ((mask == 1).astype(np.uint8)) * 255
    return Image.fromarray(vis, mode="L")


def create_overlay_image(
    image_rgb: Image.Image,
    mask: np.ndarray,
    alpha: float = 0.45,
    pet_color: tuple[int, int, int] = (255, 64, 51),
) -> Image.Image:
    """Ghép lớp phủ màu lên vùng thú cưng (mask == 1) trên ảnh gốc RGB."""
    img_rgb = image_rgb.convert("RGB")
    _validate_alignment(img_rgb, mask)

    base = np.asarray(img_rgb, dtype=np.float32).copy()
    color = np.array(pet_color, dtype=np.float32)
    pet_region = mask == 1
    base[pet_region] = (1.0 - alpha) * base[pet_region] + alpha * color
    blended = np.clip(base, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def create_transparent_cutout(image_rgb: Image.Image, mask: np.ndarray) -> Image.Image:
    """Tạo ảnh RGBA tách nền: pixel thú cưng có Alpha = 255, pixel nền có Alpha = 0."""
    img_rgb = image_rgb.convert("RGB")
    _validate_alignment(img_rgb, mask)

    rgba = np.array(img_rgb.convert("RGBA"), dtype=np.uint8)
    alpha = (mask == 1).astype(np.uint8) * 255
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")
