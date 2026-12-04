import os
import json
import time
import shutil
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import wandb

from config import DEFAULT_CONFIG
from metrics import SegmentationMetrics


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalize_image(tensor_img: torch.Tensor) -> np.ndarray:
    """Chuyển tensor (3, H, W) đã chuẩn hóa ImageNet về ảnh RGB [0, 1] để vẽ hình."""
    img = tensor_img.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


def create_overlay(img_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Phủ màu đỏ cam lên vùng dự đoán Pet (mask == 1)."""
    overlay = img_rgb.copy()
    pet_color = np.array([1.0, 0.25, 0.2], dtype=np.float32)
    pet_region = (mask == 1)
    overlay[pet_region] = (1 - alpha) * overlay[pet_region] + alpha * pet_color
    return np.clip(overlay, 0.0, 1.0)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    ckpt_path: str,
    test_loader,
    exp_name: str,
    save_dir: str,
    vis_dir: str = "results/predictions",
    drive_project_dir: str = None,
    wandb_project: str = None,
    num_vis_samples: int = 10,
    max_batches: int = None,  # Dùng cho smoke test
):
    """
    Đánh giá mô hình tốt nhất trên tập Test:
    - Xuất file test_metrics.json (mIoU, Dice, params, size, latency, VRAM).
    - Vẽ và lưu hình dự đoán trên num_vis_samples ảnh cố định đầu tiên của test_loader.
    - Log toàn bộ kết quả & ảnh lên W&B.
    """
    os.makedirs(save_dir, exist_ok=True)
    exp_vis_dir = os.path.join(vis_dir, exp_name)
    os.makedirs(exp_vis_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    # 1. Tính số lượng tham số & kích thước file checkpoint (MB)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = os.path.getsize(ckpt_path) / (1024 ** 2)

    # 2. Đánh giá metric trên tập Test + thu thập mẫu trực quan hóa
    test_metrics = SegmentationMetrics(num_classes=DEFAULT_CONFIG["num_classes"])
    vis_items = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step, (imgs, masks) in enumerate(test_loader):
        if max_batches is not None and step >= max_batches:
            break
        imgs_dev = imgs.to(device, non_blocking=True)
        logits = model(imgs_dev)
        test_metrics.update(logits, masks)

        # Lấy num_vis_samples ảnh đầu tiên của tập test
        if len(vis_items) < num_vis_samples:
            preds = torch.argmax(logits, dim=1).cpu()
            for i in range(imgs.size(0)):
                if len(vis_items) < num_vis_samples:
                    vis_items.append((imgs[i].cpu(), masks[i].cpu().numpy(), preds[i].numpy()))

    scores = test_metrics.compute()

    # 3. Đo tốc độ suy luận chuẩn (Inference Latency ms/ảnh, batch_size=1)
    dummy_input = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(10):  # Warm-up
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_runs = 50
    t0 = time.time()
    for _ in range(n_runs):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = ((time.time() - t0) / n_runs) * 1000.0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # 4. Vẽ lưới hình dự đoán (Ảnh gốc | Ground Truth | Prediction | Overlay)
    n_show = len(vis_items)
    fig, axes = plt.subplots(n_show, 4, figsize=(14, 3.2 * n_show))
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Ảnh gốc (Input)", "Nhãn thực tế (GT)", "Dự đoán (Pred)", "Phủ biên (Overlay)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")

    for idx, (img_t, gt_m, pr_m) in enumerate(vis_items):
        img_rgb = denormalize_image(img_t)
        overlay = create_overlay(img_rgb, pr_m)

        axes[idx, 0].imshow(img_rgb)
        axes[idx, 1].imshow(gt_m, cmap="gray", vmin=0, vmax=1)
        axes[idx, 2].imshow(pr_m, cmap="gray", vmin=0, vmax=1)
        axes[idx, 3].imshow(overlay)

        for col in range(4):
            axes[idx, col].axis("off")

    plt.tight_layout()
    grid_path = os.path.join(exp_vis_dir, f"{exp_name}_test_samples.png")
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Lưu file JSON tổng hợp kết quả Test
    results_summary = {
        "exp_name": exp_name,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "test_mIoU": round(scores["mIoU"], 6),
        "test_iou_bg": round(scores["iou_bg"], 6),
        "test_iou_pet": round(scores["iou_pet"], 6),
        "test_dice_pet": round(scores["dice_pet"], 6),
        "params_million": round(total_params / 1e6, 3),
        "trainable_params_million": round(trainable_params / 1e6, 3),
        "model_size_mb": round(model_size_mb, 2),
        "inference_latency_ms": round(latency_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }

    json_path = os.path.join(save_dir, "test_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)

    # 6. Log lên W&B
    run = wandb.init(
        project=wandb_project or DEFAULT_CONFIG["wandb_project"],
        name=f"{exp_name}_eval",
        group=exp_name,
        tags=["TV2", "eval"],
        config=results_summary,
    )
    wandb.log({
        "test/mIoU": results_summary["test_mIoU"],
        "test/iou_bg": results_summary["test_iou_bg"],
        "test/iou_pet": results_summary["test_iou_pet"],
        "test/dice_pet": results_summary["test_dice_pet"],
        "sys/params_million": results_summary["params_million"],
        "sys/model_size_mb": results_summary["model_size_mb"],
        "sys/inference_latency_ms": results_summary["inference_latency_ms"],
        "eval/prediction_samples": wandb.Image(grid_path, caption=f"{exp_name} - 10 mẫu test cố định"),
    })
    wandb.finish()

    # 7. Đồng bộ kết quả lên Google Drive nếu có
    if drive_project_dir:
        rel_save = os.path.relpath(save_dir)
        dst_save = os.path.join(drive_project_dir, rel_save)
        os.makedirs(dst_save, exist_ok=True)
        shutil.copy2(json_path, os.path.join(dst_save, "test_metrics.json"))

        dst_vis = os.path.join(drive_project_dir, vis_dir, exp_name)
        os.makedirs(dst_vis, exist_ok=True)
        shutil.copy2(grid_path, os.path.join(dst_vis, f"{exp_name}_test_samples.png"))

    print("\n=== KẾT QUẢ ĐÁNH GIÁ TẬP TEST ===")
    for k, v in results_summary.items():
        print(f"  {k:26s}: {v}")
    print(f"Đã lưu ảnh dự đoán mẫu tại: {grid_path}")
    return results_summary
