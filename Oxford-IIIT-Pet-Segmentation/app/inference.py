"""Giao diện suy luận PetSeg dùng chung mã E0–E4 với các thí nghiệm."""
import numpy as np
import torch
from PIL import Image

from shared.inference import IMG_SIZE, MEAN, STD, load_model
from shared.inference import predict as predict_full

__all__ = ["IMG_SIZE", "MEAN", "STD", "load_model", "predict"]


def predict(
    model: torch.nn.Module,
    image: Image.Image | np.ndarray,
    device: str | torch.device | None = None,
) -> dict | np.ndarray:
    """Trả mask cho giao diện 3 tham số, giữ kết quả đầy đủ cho lời gọi 2 tham số."""
    if device is None:
        return predict_full(model, image)

    target = torch.device(device)
    actual = next(model.parameters()).device
    if target.type != actual.type or (target.index is not None and target.index != actual.index):
        raise ValueError(f"Mô hình đang ở {actual}, thiết bị yêu cầu là {target}.")
    return predict_full(model, image)["mask"]
