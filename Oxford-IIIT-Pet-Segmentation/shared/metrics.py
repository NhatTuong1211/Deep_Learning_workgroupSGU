import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationMetrics:
    """
    Tính toán IoU từng lớp, mIoU (2 lớp) và Dice (lớp Pet) bằng cách tích lũy
    Intersection và Union trên toàn bộ tập dữ liệu (Val/Test) để tránh sai số
    do chia trung bình từng mini-batch.
    """
    def __init__(self, num_classes: int = 2, eps: float = 1e-7):
        self.num_classes = num_classes
        self.eps = eps
        self.reset()

    def reset(self):
        self.inter = torch.zeros(self.num_classes, dtype=torch.float64)
        self.union = torch.zeros(self.num_classes, dtype=torch.float64)
        self.pred_sum = torch.zeros(self.num_classes, dtype=torch.float64)
        self.target_sum = torch.zeros(self.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits: (B, C, H, W) tensor float
        targets: (B, H, W) tensor int64 chứa nhãn {0, 1}
        """
        preds = torch.argmax(logits, dim=1)  # (B, H, W)
        preds = preds.detach().cpu()
        targets = targets.detach().cpu()

        for c in range(self.num_classes):
            pred_c = (preds == c)
            target_c = (targets == c)

            self.inter[c] += (pred_c & target_c).sum().item()
            self.union[c] += (pred_c | target_c).sum().item()
            self.pred_sum[c] += pred_c.sum().item()
            self.target_sum[c] += target_c.sum().item()

    def compute(self) -> dict:
        iou_per_class = (self.inter + self.eps) / (self.union + self.eps)
        dice_per_class = (2.0 * self.inter + self.eps) / (
            self.pred_sum + self.target_sum + self.eps
        )

        iou_bg = float(iou_per_class[0].item())
        iou_pet = float(iou_per_class[1].item())
        miou = float(iou_per_class.mean().item())
        dice_pet = float(dice_per_class[1].item())

        return {
            "mIoU": miou,
            "iou_bg": iou_bg,
            "iou_pet": iou_pet,
            "dice_pet": dice_pet,
        }


class CombinedCEDiceLoss(nn.Module):
    """
    Hàm mất mát chuẩn của dự án: 0.5 * CrossEntropyLoss + 0.5 * SoftDiceLoss (lớp Pet)
    """
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)

        probs = F.softmax(logits, dim=1)[:, 1]  # Xác suất lớp Pet (class 1): (B, H, W)
        targets_pet = (targets == 1).float()

        inter = (probs * targets_pet).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + targets_pet.sum(dim=(1, 2))
        dice_score = (2.0 * inter + self.smooth) / (denom + self.smooth)
        loss_dice = 1.0 - dice_score.mean()

        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


def run_unit_test():
    """
    Kiểm tra trên ma trận 2x2 có đáp án tính tay:
    Target (4 pixel): [[1, 1],
                       [0, 0]]  -> 2 pixel Pet (1), 2 pixel Bg (0)
    Pred   (4 pixel): [[1, 0],
                       [1, 0]]  -> 2 pixel Pet (1), 2 pixel Bg (0)

    Tính tay:
    - Lớp 0 (Background):
      Target_0 = {(1,0), (1,1)} (2 px), Pred_0 = {(0,1), (1,1)} (2 px)
      Inter_0 = {(1,1)} -> 1 px | Union_0 = {(0,1), (1,0), (1,1)} -> 3 px
      => IoU_bg = 1 / 3 = 0.333333
    - Lớp 1 (Pet):
      Target_1 = {(0,0), (0,1)} (2 px), Pred_1 = {(0,0), (1,0)} (2 px)
      Inter_1 = {(0,0)} -> 1 px | Union_1 = {(0,0), (0,1), (1,0)} -> 3 px
      => IoU_pet = 1 / 3 = 0.333333
      => Dice_pet = (2 * 1) / (2 + 2) = 2 / 4 = 0.500000
    - Trung bình 2 lớp:
      => mIoU = (1/3 + 1/3) / 2 = 1 / 3 = 0.333333
    """
    targets = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.long)  # (1, 2, 2)
    # Tạo logits sao cho argmax ra [[1, 0], [1, 0]]
    logits = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    logits[0, 1, 0, 0] = 5.0  # pred = 1
    logits[0, 0, 0, 1] = 5.0  # pred = 0
    logits[0, 1, 1, 0] = 5.0  # pred = 1
    logits[0, 0, 1, 1] = 5.0  # pred = 0

    metric = SegmentationMetrics(num_classes=2)
    metric.update(logits, targets)
    res = metric.compute()

    print("--- KẾT QUẢ TEST METRICS TRÊN MA TRẬN 2x2 ---")
    for k, v in res.items():
        print(f"  {k:10s}: {v:.6f}")

    assert abs(res["iou_bg"] - 1/3) < 1e-5, "Sai IoU_bg!"
    assert abs(res["iou_pet"] - 1/3) < 1e-5, "Sai IoU_pet!"
    assert abs(res["mIoU"] - 1/3) < 1e-5, "Sai mIoU!"
    assert abs(res["dice_pet"] - 0.5) < 1e-5, "Sai Dice_pet!"

    # Test hàm loss
    criterion = CombinedCEDiceLoss()
    loss_val = criterion(logits, targets)
    print(f"  CombinedLoss: {loss_val.item():.6f}")
    print("Tất cả assertion của metrics.py và CombinedCEDiceLoss đều Đạt 100%!")


if __name__ == "__main__":
    run_unit_test()
