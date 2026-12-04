import os
import csv
import time
import random
import shutil
import subprocess
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb

from config import DEFAULT_CONFIG
from metrics import SegmentationMetrics, CombinedCEDiceLoss


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit_id() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return commit
    except Exception:
        return "no-git-repo"


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    exp_name: str,
    save_dir: str,
    drive_save_dir: str = None,
    config: dict = None,
    wandb_project: str = None,
    wandb_group: str = None,
    wandb_tags: list = None,
    resume: bool = True,
    max_batches: int = None,  # Dùng cho smoke test (ví dụ max_batches=3)
):
    """
    Hàm huấn luyện dùng chung cho E0 - E4.
    - Lưu train_log.csv theo từng epoch (đúng 10 cột quy định).
    - Lưu best_model.pth theo best val_mIoU và last_checkpoint.pth để resume.
    - Đồng bộ trực tiếp lên drive_save_dir mỗi epoch để chống mất dữ liệu trên Colab.
    """
    cfg = DEFAULT_CONFIG.copy()
    if config:
        cfg.update(config)

    set_seed(cfg["seed"])
    os.makedirs(save_dir, exist_ok=True)
    if drive_save_dir:
        os.makedirs(drive_save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    use_amp = bool(cfg.get("use_amp", True) and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    criterion = CombinedCEDiceLoss(
        ce_weight=cfg["ce_weight"], dice_weight=cfg["dice_weight"]
    )
    optimizer = AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["eta_min"]
    )

    csv_path = os.path.join(save_dir, "train_log.csv")
    best_ckpt_path = os.path.join(save_dir, "best_model.pth")
    last_ckpt_path = os.path.join(save_dir, "last_checkpoint.pth")

    csv_headers = [
        "epoch", "train_loss", "val_loss", "val_mIoU",
        "val_iou_bg", "val_iou_pet", "val_dice_pet",
        "lr", "epoch_time_sec", "vram_mb"
    ]

    start_epoch = 1
    best_val_miou = -1.0
    best_epoch = -1

    # Kiểm tra resume nếu có checkpoint cũ 
    if resume and drive_save_dir and not os.path.exists(last_ckpt_path):
        drive_last = os.path.join(drive_save_dir, "last_checkpoint.pth")
        if os.path.exists(drive_last):
            shutil.copy2(drive_last, last_ckpt_path)
        drive_best = os.path.join(drive_save_dir, "best_model.pth")
        if os.path.exists(drive_best):
            shutil.copy2(drive_best, best_ckpt_path)
        drive_csv = os.path.join(drive_save_dir, "train_log.csv")
        if os.path.exists(drive_csv):
            shutil.copy2(drive_csv, csv_path)

    if resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_miou = ckpt.get("best_val_miou", -1.0)
        best_epoch = ckpt.get("best_epoch", -1)
        print(f"Resume '{exp_name}' từ epoch {start_epoch} (Best val_mIoU hiện tại: {best_val_miou:.4f})")

    if start_epoch == 1 or not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_headers)

    # Khởi tạo W&B kèm toàn bộ cấu hình + git commit ID
    run_cfg = cfg.copy()
    run_cfg["exp_name"] = exp_name
    run_cfg["git_commit"] = get_git_commit_id()
    run_cfg["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    run = wandb.init(
        project=wandb_project or cfg["wandb_project"],
        name=exp_name,
        group=wandb_group or exp_name,
        tags=wandb_tags or ["TV2"],
        config=run_cfg,
        resume="allow" if resume else None,
    )

    total_train_start = time.time()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        ep_start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # --- TRAIN ---
        model.train()
        train_loss_sum = 0.0
        train_steps = 0

        for step, (imgs, masks) in enumerate(train_loader):
            if max_batches is not None and step >= max_batches:
                break
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item()
            train_steps += 1

        train_loss = train_loss_sum / max(train_steps, 1)

        # --- VALIDATION ---
        model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        val_metrics = SegmentationMetrics(num_classes=cfg["num_classes"])

        with torch.no_grad():
            for step, (imgs, masks) in enumerate(val_loader):
                if max_batches is not None and step >= max_batches:
                    break
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, masks)

                val_loss_sum += loss.item()
                val_steps += 1
                val_metrics.update(logits, masks)

        val_loss = val_loss_sum / max(val_steps, 1)
        scores = val_metrics.compute()
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        ep_time = time.time() - ep_start
        vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        # Ghi CSV
        row = [
            epoch,
            round(train_loss, 6),
            round(val_loss, 6),
            round(scores["mIoU"], 6),
            round(scores["iou_bg"], 6),
            round(scores["iou_pet"], 6),
            round(scores["dice_pet"], 6),
            round(current_lr, 8),
            round(ep_time, 2),
            round(vram_mb, 1),
        ]
        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Log W&B
        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/mIoU": scores["mIoU"],
                "val/iou_bg": scores["iou_bg"],
                "val/iou_pet": scores["iou_pet"],
                "val/dice_pet": scores["dice_pet"],
                "train/lr": current_lr,
                "sys/epoch_time_sec": ep_time,
                "sys/vram_mb": vram_mb,
            },
            step=epoch,
        )

        # Lưu best checkpoint theo best val_mIoU
        is_best = scores["mIoU"] > best_val_miou
        if is_best:
            best_val_miou = scores["mIoU"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "exp_name": exp_name,
                    "model_state_dict": model.state_dict(),
                    "best_val_miou": best_val_miou,
                    "val_scores": scores,
                    "config": run_cfg,
                },
                best_ckpt_path,
            )

        # Lưu last checkpoint để resume
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_miou": best_val_miou,
                "best_epoch": best_epoch,
            },
            last_ckpt_path,
        )

        # Đồng bộ thẳng lên Google Drive ngay sau mỗi epoch
        if drive_save_dir:
            shutil.copy2(csv_path, os.path.join(drive_save_dir, "train_log.csv"))
            shutil.copy2(last_ckpt_path, os.path.join(drive_save_dir, "last_checkpoint.pth"))
            if is_best:
                shutil.copy2(best_ckpt_path, os.path.join(drive_save_dir, "best_model.pth"))

        star = " BEST" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{cfg['epochs']:02d}] "
            f"TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
            f"Val mIoU: {scores['mIoU']:.4f} (Pet: {scores['iou_pet']:.4f}) | "
            f"Dice: {scores['dice_pet']:.4f} | LR: {current_lr:.2e} | "
            f"Time: {ep_time:.1f}s | VRAM: {vram_mb:.0f}MB{star}"
        )

    total_time = time.time() - total_train_start
    wandb.summary["best_epoch"] = best_epoch
    wandb.summary["best_val_mIoU"] = best_val_miou
    wandb.summary["total_train_time_sec"] = round(total_time, 2)
    wandb.finish()

    print(f"\nHoàn tất huấn luyện '{exp_name}' trong {total_time:.1f}s | Best Epoch: {best_epoch} (Val mIoU = {best_val_miou:.4f})")
    return best_ckpt_path
