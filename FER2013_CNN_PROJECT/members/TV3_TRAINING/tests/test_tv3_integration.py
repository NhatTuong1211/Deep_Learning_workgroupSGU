import torch
import torch.nn as nn

from src.data.dataset import create_dataloaders
from src.models.cnn_model import build_model
from src.models.model_config import get_default_config


def main():

    print("========== TV3 INTEGRATION TEST ==========")

    # Bước 1: Chọn thiết bị
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Bước 2: Tạo DataLoader từ TV1
    loaders = create_dataloaders(
        csv_path="data/raw/FER2013/fer2013.csv",
        batch_size=64,
        num_workers=0,
        use_aug=True,
        seed=42
    )

    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    print("\n--- DATASET INFORMATION ---")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    # Bước 3: Lấy một batch dữ liệu
    images, labels = next(iter(train_loader))

    print("\n--- INPUT INFORMATION ---")
    print("Images:", images.shape)
    print("Labels:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    # Bước 4: Khởi tạo mô hình từ TV2
    config = get_default_config()
    model = build_model(config).to(device)

    images = images.to(device)
    labels = labels.to(device)

    # Bước 5: Kiểm tra Forward
    logits = model(images)

    print("\n--- MODEL OUTPUT ---")
    print("Logits:", logits.shape)

    # Bước 6: Kiểm tra Loss
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, labels)

    print("Loss:", loss.item())

    # Bước 7: Kiểm tra Backward
    model.zero_grad()
    loss.backward()

    print("Backward successful!")
    print("\n========== TEST PASSED ==========")


if __name__ == "__main__":
    main()
