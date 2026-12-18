"""Tiền xử lý dữ liệu Oxford-IIIT Pet cho bài toán phân đoạn (TV1).

Gồm: tìm thư mục dữ liệu thô, đọc cấu hình, chuyển trimap -> mask nhị phân
theo Border policy, và phép biến đổi đồng bộ ảnh + mask.

Lưu ý: torch/torchvision chỉ được import khi thật sự dùng (trong _torch_modules)
để split_data.py gọi find_raw_dirs được mà không cần cài torch.
"""
import glob
import json
import os
import random

import numpy as np

# Thứ tự ưu tiên khi không truyền đường dẫn config
DEFAULT_CONFIG_PATHS = (
    "data/splits/split_config.json",
    "shared/split_config.json",
)

def load_split_config(config_path=None):
    """Đọc split_config.json và kiểm tra đồng bộ nếu tồn tại ở cả hai thư mục.

    - Không truyền đường dẫn: ưu tiên data/splits/split_config.json, đồng thời
      đối chiếu với shared/split_config.json (nếu cùng tồn tại) để báo lỗi khi lệch.
    - Có truyền đường dẫn: đọc trực tiếp tệp đó.
    """
    if config_path is not None:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Không tìm thấy split_config.json tại: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    existing_configs = [p for p in DEFAULT_CONFIG_PATHS if os.path.exists(p)]
    if not existing_configs:
        raise FileNotFoundError(f"Không tìm thấy split_config.json tại: {DEFAULT_CONFIG_PATHS}")

    if len(existing_configs) == 2:
        with open(existing_configs[0], "r", encoding="utf-8") as f1, open(existing_configs[1], "r", encoding="utf-8") as f2:
            if json.load(f1) != json.load(f2):
                raise ValueError(
                    "Phát hiện lệch cấu hình giữa data/splits/split_config.json và shared/split_config.json. "
                    "Vui lòng đồng bộ từ nguồn chuẩn data/splits/split_config.json."
                )

    with open(existing_configs[0], "r", encoding="utf-8") as f:
        return json.load(f)

def _torch_modules():
    # Gọi trong __call__ chứ không lưu vào self: module không pickle được,
    # lưu vào self sẽ lỗi khi DataLoader dùng num_workers > 0 trên Windows.
    import torch
    import torchvision.transforms.functional as TF
    return torch, TF


def find_raw_dirs(raw_dir="data/raw"):
    """Trả về (images_dir, trimaps_dir) bên trong data/raw, bất kể cách giải nén."""
    def pick(dir_name, ext):
        pattern = os.path.join(raw_dir, "**", dir_name)
        for path in sorted(glob.glob(pattern, recursive=True)):
            if os.path.isdir(path) and any(
                f.lower().endswith(ext) and not f.startswith("._")
                for f in os.listdir(path)
            ):
                return path
        return None

    images_dir = pick("images", ".jpg")
    trimaps_dir = pick("trimaps", ".png")
    if images_dir is None or trimaps_dir is None:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục images/ (.jpg) hoặc trimaps/ (.png) trong '{raw_dir}'. "
            "Kiểm tra lại việc giải nén dữ liệu vào data/raw/."
        )
    return images_dir, trimaps_dir




def decode_trimap(mask_arr, policy="merge_3_to_pet_1"):
    """
    Chuyển đổi trimap gốc {1: Pet, 2: Background, 3: Border} thành mask nhị phân {0, 1}.
    Riêng policy ignore_index_255 thì vùng biên mang giá trị 255.
    Báo lỗi nếu trimap có nhãn ngoài {1, 2, 3}.
    """
    valid_values = set(np.unique(mask_arr).tolist())
    if not valid_values.issubset({1, 2, 3}):
        raise ValueError(f"Trimap chứa nhãn không hợp lệ: {sorted(valid_values)}")

    binary_mask = np.zeros_like(mask_arr, dtype=np.uint8)
    if policy == "merge_3_to_pet_1":
        binary_mask[(mask_arr == 1) | (mask_arr == 3)] = 1
    elif policy == "merge_3_to_bg_0":
        binary_mask[mask_arr == 1] = 1
    elif policy == "ignore_index_255":
        binary_mask[mask_arr == 1] = 1
        binary_mask[mask_arr == 3] = 255
    else:
        raise ValueError(f"Unsupported border_policy: {policy}")
    return binary_mask


class SynchronizedPetTransform:
    """
    Tiền xử lý và tăng cường dữ liệu đồng bộ cho cặp (image, mask).
    Ảnh: bilinear; mask: nearest. Augmentation chỉ chạy khi is_train=True.
    """
    def __init__(self, img_size=(256, 256), mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225), aug_cfg=None, is_train=True):
        self.img_size = tuple(img_size)
        self.mean = list(mean)
        self.std = list(std)
        self.aug_cfg = aug_cfg or {}
        self.is_train = is_train

    def __call__(self, img_pil, mask_pil):
        torch, TF = _torch_modules()

        img_pil = TF.resize(img_pil, self.img_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask_pil = TF.resize(mask_pil, self.img_size, interpolation=TF.InterpolationMode.NEAREST)

        if self.is_train:
            if random.random() < self.aug_cfg.get("horizontal_flip_p", 0.5):
                img_pil = TF.hflip(img_pil)
                mask_pil = TF.hflip(mask_pil)

            deg = self.aug_cfg.get("rotation_degrees", 15)
            if deg > 0:
                angle = random.uniform(-deg, deg)
                mask_fill = int(self.aug_cfg.get("mask_rotate_fill", 0))
                img_pil = TF.rotate(img_pil, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
                mask_pil = TF.rotate(mask_pil, angle, interpolation=TF.InterpolationMode.NEAREST, fill=mask_fill)

            b_val = self.aug_cfg.get("brightness", 0.2)
            c_val = self.aug_cfg.get("contrast", 0.2)
            if b_val > 0:
                img_pil = TF.adjust_brightness(img_pil, random.uniform(max(0.0, 1.0 - b_val), 1.0 + b_val))
            if c_val > 0:
                img_pil = TF.adjust_contrast(img_pil, random.uniform(max(0.0, 1.0 - c_val), 1.0 + c_val))

        img_tensor = TF.normalize(TF.to_tensor(img_pil), mean=self.mean, std=self.std)
        mask_tensor = torch.as_tensor(np.array(mask_pil), dtype=torch.long)
        return img_tensor, mask_tensor


def denormalize_image(tensor_img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Đưa tensor đã chuẩn hóa về ảnh HxWx3 trong [0, 1] để hiển thị."""
    torch, _ = _torch_modules()
    mean_t = torch.tensor(mean, device=tensor_img.device).view(3, 1, 1)
    std_t = torch.tensor(std, device=tensor_img.device).view(3, 1, 1)
    img = (tensor_img * std_t + mean_t).clamp(0.0, 1.0)
    return img.detach().cpu().permute(1, 2, 0).numpy()
