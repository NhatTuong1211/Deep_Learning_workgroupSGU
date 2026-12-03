"""PyTorch Dataset và DataLoader cho dữ liệu FER2013 (grayscale 1x48x48)."""

from typing import Callable, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.label_mapping import NUM_CLASSES
from src.data.preprocessing import get_transforms


def _parse_pixel_string(pixel_str: object, img_size: int = 48) -> np.ndarray:
    """Chuyển chuỗi pixels thành mảng float32 dạng [1, H, W] trong khoảng [0.0, 1.0]."""
    if not isinstance(pixel_str, str) or not pixel_str.strip():
        raise ValueError("Chuỗi pixels rỗng hoặc không hợp lệ.")

    tokens = pixel_str.strip().split()
    expected_len = img_size * img_size
    if len(tokens) != expected_len:
        raise ValueError(f"Số lượng pixel kỳ vọng {expected_len}, nhận {len(tokens)}.")

    arr = np.asarray(tokens, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Chuỗi pixels chứa giá trị NaN hoặc Inf.")

    arr_01 = np.clip(arr, 0.0, 255.0) / 255.0
    return arr_01.reshape(1, img_size, img_size)


class FER2013Dataset(Dataset):
    """Dataset FER2013 trả về (image_tensor [1, 48, 48] float32, label_tensor torch.long)."""

    def __init__(
        self,
        csv_path: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        img_size: int = 48,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.csv_path = str(csv_path)
        self.split = split.lower()
        self.transform = transform
        self.img_size = int(img_size)

        if self.split not in {"train", "val", "validation", "test"}:
            raise ValueError(f"Split không hợp lệ: '{split}'. Chọn 'train', 'val'/'validation', hoặc 'test'.")

        df = pd.read_csv(self.csv_path, encoding="utf-8")
        if "emotion" not in df.columns or "pixels" not in df.columns:
            raise KeyError("File CSV bắt buộc phải có cột 'emotion' và 'pixels'.")

        # Lọc nhãn hợp lệ trong 0..6
        df = df[df["emotion"].isin(range(NUM_CLASSES))].copy()
        df["emotion"] = df["emotion"].astype(np.int64)

        valid_images = []
        keep_indices = []
        for idx, px in df["pixels"].items():
            try:
                valid_images.append(_parse_pixel_string(px, img_size=self.img_size))
                keep_indices.append(idx)
            except ValueError:
                continue

        df = df.loc[keep_indices].reset_index(drop=True)
        images_by_pos = {pos: img for pos, img in enumerate(valid_images)}

        usage_lower = (
            df["Usage"].astype(str).str.strip().str.lower()
            if "Usage" in df.columns
            else pd.Series([""] * len(df))
        )
        has_public_test = (usage_lower == "publictest").any()
        has_private_test = (usage_lower == "privatetest").any()

        if has_public_test and has_private_test:
            if self.split == "train":
                selected = df.index[usage_lower == "training"].to_numpy()
            elif self.split in {"val", "validation"}:
                selected = df.index[usage_lower == "publictest"].to_numpy()
            else:
                selected = df.index[usage_lower == "privatetest"].to_numpy()
        else:
            # Chia cố định theo seed theo từng lớp để giữ tỷ lệ nhãn cân đối
            rng = np.random.default_rng(seed)
            train_idx, val_idx, test_idx = [], [], []
            for cls_id in range(NUM_CLASSES):
                cls_positions = df.index[df["emotion"] == cls_id].to_numpy()
                shuffled = rng.permutation(cls_positions)
                n_cls = len(shuffled)
                n_test = int(round(n_cls * test_ratio))
                n_val = int(round(n_cls * val_ratio))
                if n_test + n_val >= n_cls and n_cls >= 3:
                    n_test = max(1, n_cls // 6)
                    n_val = max(1, n_cls // 6)

                test_idx.extend(shuffled[:n_test].tolist())
                val_idx.extend(shuffled[n_test : n_test + n_val].tolist())
                train_idx.extend(shuffled[n_test + n_val :].tolist())

            if self.split == "train":
                selected = np.array(sorted(train_idx), dtype=np.int64)
            elif self.split in {"val", "validation"}:
                selected = np.array(sorted(val_idx), dtype=np.int64)
            else:
                selected = np.array(sorted(test_idx), dtype=np.int64)

        self.images: np.ndarray = (
            np.stack([images_by_pos[int(i)] for i in selected], axis=0)
            if len(selected) > 0
            else np.empty((0, 1, self.img_size, self.img_size), dtype=np.float32)
        )
        self.labels: np.ndarray = df.loc[selected, "emotion"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_tensor = torch.from_numpy(self.images[idx].copy()).float()
        if self.transform is not None:
            img_tensor = self.transform(img_tensor)
        img_tensor = img_tensor.float()

        label_tensor = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return img_tensor, label_tensor


def create_dataloaders(
    csv_path: str,
    batch_size: int = 64,
    num_workers: int = 2,
    use_aug: bool = True,
    mean: float = 0.5,
    std: float = 0.5,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    pin_memory: Optional[bool] = None,
) -> Dict[str, DataLoader]:
    """Tạo DataLoader cho train, val, test; chỉ bật shuffle=True cho train."""
    if batch_size <= 0:
        raise ValueError("batch_size phải lớn hơn 0.")

    train_tf, eval_tf = get_transforms(use_aug=use_aug, mean=mean, std=std)

    train_ds = FER2013Dataset(
        csv_path=csv_path,
        split="train",
        transform=train_tf,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    val_ds = FER2013Dataset(
        csv_path=csv_path,
        split="val",
        transform=eval_tf,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    test_ds = FER2013Dataset(
        csv_path=csv_path,
        split="test",
        transform=eval_tf,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
