import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from shared.preprocessing import load_split_config, decode_trimap, SynchronizedPetTransform


class OxfordPetSegmentationDataset(Dataset):
    def __init__(self, csv_path, config=None, is_train=True, return_meta=False):
        self.df = pd.read_csv(csv_path)
        self.config = config or load_split_config()
        self.is_train = is_train
        self.return_meta = return_meta
        self.border_policy = self.config.get("border_policy", "merge_3_to_pet_1")
        self.transform = SynchronizedPetTransform(
            img_size=self.config.get("img_size", [256, 256]),
            mean=self.config.get("mean", [0.485, 0.456, 0.406]),
            std=self.config.get("std", [0.229, 0.224, 0.225]),
            aug_cfg=self.config.get("augmentation", {}),
            is_train=self.is_train
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row["img_path"]) as im:
            img_pil = im.convert("RGB")
        with Image.open(row["mask_path"]) as mk:
            mask_arr = np.array(mk)

        binary_mask = decode_trimap(mask_arr, policy=self.border_policy)
        mask_pil = Image.fromarray(binary_mask)

        img_tensor, mask_tensor = self.transform(img_pil, mask_pil)

        if self.return_meta:
            return img_tensor, mask_tensor, {
                "stem": row["stem"],
                "breed": row["breed"],
                "species": row["species"]
            }
        return img_tensor, mask_tensor


def build_dataloaders(splits_dir="data/splits", config_path="shared/split_config.json",
                      batch_size=None, num_workers=None, return_meta=False):
    cfg = load_split_config(config_path)
    bs = batch_size if batch_size is not None else cfg.get("batch_size", 16)
    nw = num_workers if num_workers is not None else cfg.get("num_workers", 2)
    pin_mem = torch.cuda.is_available()

    train_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "train.csv"), cfg, is_train=True, return_meta=return_meta)
    val_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "val.csv"), cfg, is_train=False, return_meta=return_meta)
    test_ds = OxfordPetSegmentationDataset(os.path.join(splits_dir, "test.csv"), cfg, is_train=False, return_meta=return_meta)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin_mem, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin_mem)

    return train_loader, val_loader, test_loader
