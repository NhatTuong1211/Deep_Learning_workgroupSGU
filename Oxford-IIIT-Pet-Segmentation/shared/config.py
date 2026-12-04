"""
Cấu hình chuẩn dùng chung cho toàn bộ thực nghiệm E0 - E4.
Dự án: Oxford-IIIT Pet Segmentation
"""

DEFAULT_CONFIG = {
    # Dữ liệu & Split
    "img_size": [256, 256],
    "num_classes": 2,
    "class_names": ["Background", "Pet"],
    "seed": 42,
    "batch_size": 16,
    "num_workers": 2,

    # Huấn luyện (Training)
    "epochs": 25,
    "loss_name": "0.5*CE + 0.5*Dice",
    "ce_weight": 0.5,
    "dice_weight": 0.5,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "scheduler": "CosineAnnealingLR",
    "eta_min": 1e-6,
    "use_amp": True,

    # Đánh giá & Tiêu chí lưu
    "save_metric": "val_mIoU",
    "convergence_threshold_miou": 0.85,  # Ngưỡng hội tụ cho RQ3
    "num_vis_samples": 10,               # 10 ảnh đầu của tập test.csv

    # W&B Project mặc định
    "wandb_project": "TV2_Oxford_Pet_Segmentation",
}
