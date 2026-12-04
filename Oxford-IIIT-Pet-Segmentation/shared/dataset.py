"""Dataset / DataLoader cho bài toán phân đoạn Oxford-IIIT Pet (TV1).

API bàn giao cho TV2:
    from dataset import build_dataloaders
    train_loader, val_loader, test_loader = build_dataloaders()

Đọc data/splits/{train,val,test}.csv (cần cột `stem`; có thêm `breed`, `species`
thì dùng cho meta). Đường dẫn ảnh/mask được dựng lại từ `stem` + data/raw/ nên
chạy được trên mọi hệ điều hành, không phụ thuộc đường dẫn lưu trong CSV.
"""
import os
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

# Chạy được cả khi import như một package (shared.dataset) lẫn như module rời.
try:
    from .preprocessing import (
        find_raw_dirs, load_split_config, decode_trimap, SynchronizedPetTransform
    )
except ImportError:
    from preprocessing import (
        find_raw_dirs, load_split_config, decode_trimap, SynchronizedPetTransform
    )


class OxfordPetSegmentationDataset(Dataset):
    def __init__(self, csv_path, config=None, is_train=True, return_meta=False):
        df = pd.read_csv(csv_path)
        if "stem" not in df.columns:
            raise ValueError(f"{csv_path} thiếu cột 'stem'.")
        self.config = config or load_split_config()
        self.is_train = is_train
        self.return_meta = return_meta
        self.border_policy = self.config.get("border_policy", "merge_3_to_pet_1")

        self.images_dir, self.trimaps_dir = find_raw_dirs(self.config.get("raw_dir", "data/raw"))
        self.stems = df["stem"].astype(str).tolist()
        self.breeds = df["breed"].astype(str).tolist() if "breed" in df.columns else [""] * len(df)
        self.species = df["species"].astype(str).tolist() if "species" in df.columns else ["Unknown"] * len(df)

        self.transform = SynchronizedPetTransform(
            img_size=self.config.get("img_size", [256, 256]),
            mean=self.config.get("mean", [0.485, 0.456, 0.406]),
            std=self.config.get("std", [0.229, 0.224, 0.225]),
            aug_cfg=self.config.get("augmentation", {}),
            is_train=self.is_train
        )

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        with Image.open(os.path.join(self.images_dir, f"{stem}.jpg")) as im:
            img_pil = im.convert("RGB")
        with Image.open(os.path.join(self.trimaps_dir, f"{stem}.png")) as mk:
            mask_arr = np.array(mk)

        binary_mask = decode_trimap(mask_arr, policy=self.border_policy)
        mask_pil = Image.fromarray(binary_mask)

        img_tensor, mask_tensor = self.transform(img_pil, mask_pil)

        if self.return_meta:
            return img_tensor, mask_tensor, {
                "stem": stem,
                "breed": self.breeds[idx],
                "species": self.species[idx]
            }
        return img_tensor, mask_tensor


def _seed_worker(worker_id):
    """Cố định seed augmentation cho từng worker để chạy lại cho kết quả giống nhau."""
    worker_seed = torch.initial_seed() % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def build_dataloaders(splits_dir="data/splits", config_path=None,
                      batch_size=None, num_workers=None, return_meta=False, seed=None):
    cfg = load_split_config(config_path)
    bs = batch_size if batch_size is not None else cfg.get("batch_size", 16)
    nw = num_workers if num_workers is not None else cfg.get("num_workers", 2)
    pin_mem = torch.cuda.is_available()

    train_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "train.csv"), cfg, is_train=True, return_meta=return_meta)
    val_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "val.csv"), cfg, is_train=False, return_meta=return_meta)
    test_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "test.csv"), cfg, is_train=False, return_meta=return_meta)

    generator = torch.Generator()
    generator.manual_seed(int(seed if seed is not None else cfg.get("seed", 42)))

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin_mem,
                              drop_last=False, worker_init_fn=_seed_worker, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin_mem)

    return train_loader, val_loader, test_loader
