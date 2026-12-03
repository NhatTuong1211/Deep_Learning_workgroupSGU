"""Tiền xử lý và tăng cường dữ liệu nhẹ cho ảnh FER2013 (grayscale 1x48x48)."""

from typing import Tuple, Union
import numpy as np
import torch
from torchvision import transforms


def preprocess_image_01(
    image: Union[np.ndarray, torch.Tensor],
    img_size: int = 48,
) -> torch.Tensor:
    """Chuẩn hóa ảnh đầu vào thành tensor float32 dạng [1, H, W] nằm trong khoảng [0.0, 1.0]."""
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
    elif isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy().astype(np.float32)
    else:
        raise TypeError("Ảnh đầu vào phải là numpy.ndarray hoặc torch.Tensor.")

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)

    if arr.max() > 1.0 or arr.min() < 0.0:
        arr = np.clip(arr, 0.0, 255.0) / 255.0
    else:
        arr = np.clip(arr, 0.0, 1.0)

    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim == 3 and arr.shape[0] != 1:
        if arr.shape[-1] == 1:
            arr = np.transpose(arr, (2, 0, 1))
        elif arr.shape[0] == 3:
            arr = (0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2])[np.newaxis, :, :]
        else:
            raise ValueError(f"Kỳ vọng ảnh 1 kênh (grayscale), nhận shape={arr.shape}.")

    tensor = torch.from_numpy(arr).float()
    if tensor.shape[-2:] != (img_size, img_size):
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return tensor.float()


def get_eval_transform(mean: float = 0.5, std: float = 0.5) -> transforms.Compose:
    """Pipeline chuẩn hóa cố định cho validation và test (không augmentation ngẫu nhiên)."""
    if std <= 0:
        raise ValueError("std phải lớn hơn 0.")
    return transforms.Compose([
        transforms.Normalize(mean=[mean], std=[std]),
    ])


def get_train_augmentation(
    flip_prob: float = 0.5,
    rotation_deg: float = 10.0,
) -> transforms.Compose:
    """Tăng cường dữ liệu nhẹ cho tập train: lật ngang và xoay góc nhỏ (±rotation_deg)."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=flip_prob),
        transforms.RandomRotation(degrees=rotation_deg),
    ])


def get_transforms(
    use_aug: bool = True,
    mean: float = 0.5,
    std: float = 0.5,
    flip_prob: float = 0.5,
    rotation_deg: float = 10.0,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Trả về (train_transform, eval_transform); val/test luôn không có augmentation."""
    eval_tf = get_eval_transform(mean=mean, std=std)
    if use_aug:
        aug_tf = get_train_augmentation(flip_prob=flip_prob, rotation_deg=rotation_deg)
        train_tf = transforms.Compose([aug_tf, eval_tf])
    else:
        train_tf = eval_tf
    return train_tf, eval_tf
