import json
import random
import numpy as np
import torch
import torchvision.transforms.functional as TF


def load_split_config(config_path="shared/split_config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def decode_trimap(mask_arr, policy="merge_3_to_pet_1"):
    """
    Chuyển đổi trimap gốc {1: Pet, 2: Background, 3: Border} thành mask nhị phân {0, 1}.
    """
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
    """
    def __init__(self, img_size=(256, 256), mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225), aug_cfg=None, is_train=True):
        self.img_size = tuple(img_size)
        self.mean = list(mean)
        self.std = list(std)
        self.aug_cfg = aug_cfg or {}
        self.is_train = is_train

    def __call__(self, img_pil, mask_pil):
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
    mean_t = torch.tensor(mean, device=tensor_img.device).view(3, 1, 1)
    std_t = torch.tensor(std, device=tensor_img.device).view(3, 1, 1)
    img = (tensor_img * std_t + mean_t).clamp(0.0, 1.0)
    return img.detach().cpu().permute(1, 2, 0).numpy()
