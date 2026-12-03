"""Tạo bảng thống kê, biểu đồ phân phối lớp và lưới ảnh mẫu cho FER2013."""

from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.label_mapping import IDX_TO_LABEL, NUM_CLASSES


def _parse_pixels_48x48(pixel_str: object, img_size: int = 48) -> Optional[np.ndarray]:
    """Chuyển chuỗi pixels thành mảng 48x48 float32 nếu hợp lệ; ngược lại trả về None."""
    if not isinstance(pixel_str, str) or not pixel_str.strip():
        return None
    tokens = pixel_str.strip().split()
    if len(tokens) != img_size * img_size:
        return None
    try:
        arr = np.asarray(tokens, dtype=np.float32)
    except ValueError:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(img_size, img_size)


def run_eda(
    csv_path: str = "fer2013.csv",
    output_dir: str = "results/dataset",
    samples_per_class: int = 3,
) -> pd.DataFrame:
    """Chạy EDA và lưu dataset_summary.csv, class_distribution.png, sample_grid.png."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, encoding="utf-8")
    split_series = df["Usage"].fillna("MISSING") if "Usage" in df.columns else pd.Series(["ALL"] * len(df))

    # 1. Bảng thống kê số mẫu theo split và theo 7 lớp (0..6)
    summary_df = pd.crosstab(split_series, df["emotion"], margins=True, margins_name="Total")
    summary_df = summary_df.reindex(
        columns=[c for c in range(NUM_CLASSES) if c in summary_df.columns] + (["Total"] if "Total" in summary_df.columns else []),
        fill_value=0,
    )
    rename_map = {i: f"{i}_{IDX_TO_LABEL[i]}" for i in range(NUM_CLASSES) if i in summary_df.columns}
    summary_df = summary_df.rename(columns=rename_map)

    # Thêm cột tổng hợp theo từng lớp ở hàng cuối (nếu chưa có)
    class_cols = [f"{i}_{IDX_TO_LABEL[i]}" for i in range(NUM_CLASSES) if f"{i}_{IDX_TO_LABEL[i]}" in summary_df.columns]
    if "Total" in summary_df.columns:
        summary_df["Row_Total"] = summary_df[class_cols].sum(axis=1)

    summary_csv_path = out_path / "dataset_summary.csv"
    summary_df.to_csv(summary_csv_path, encoding="utf-8")

    # 2. Biểu đồ phân phối 7 lớp theo split
    plot_df = pd.crosstab(split_series, df["emotion"]).reindex(columns=range(NUM_CLASSES), fill_value=0)
    plot_df.columns = [f"{i}: {IDX_TO_LABEL[i]}" for i in range(NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df.T.plot(kind="bar", ax=ax)
    ax.set_title("Phân phối số lượng mẫu theo 7 lớp cảm xúc (FER2013)")
    ax.set_xlabel("Lớp cảm xúc")
    ax.set_ylabel("Số lượng mẫu")
    ax.legend(title="Split / Usage")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    dist_png_path = out_path / "class_distribution.png"
    plt.savefig(dist_png_path, dpi=150)
    plt.close(fig)

    # 3. Lưới ảnh mẫu có nhãn (mỗi lớp tối đa samples_per_class ảnh hợp lệ)
    fig, axes = plt.subplots(NUM_CLASSES, samples_per_class, figsize=(samples_per_class * 2.4, NUM_CLASSES * 2.2))
    for cls_idx in range(NUM_CLASSES):
        subset = df[df["emotion"] == cls_idx]
        valid_imgs = []
        for _, row in subset.iterrows():
            img = _parse_pixels_48x48(row["pixels"], img_size=48)
            if img is not None:
                valid_imgs.append(img)
            if len(valid_imgs) == samples_per_class:
                break

        for col_idx in range(samples_per_class):
            ax_cell = axes[cls_idx, col_idx] if samples_per_class > 1 else axes[cls_idx]
            if col_idx < len(valid_imgs):
                ax_cell.imshow(valid_imgs[col_idx], cmap="gray", vmin=0, vmax=255)
                ax_cell.set_title(f"{cls_idx}: {IDX_TO_LABEL[cls_idx]}", fontsize=9, fontweight="bold")
            else:
                ax_cell.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=9)
            ax_cell.axis("off")

    plt.suptitle("Lưới ảnh mẫu 48x48 theo từng lớp cảm xúc", fontsize=12, y=0.995)
    plt.tight_layout()
    grid_png_path = out_path / "sample_grid.png"
    plt.savefig(grid_png_path, dpi=150)
    plt.close(fig)

    print("Đã xuất thành công các file EDA:")
    print(" -", summary_csv_path)
    print(" -", dist_png_path)
    print(" -", grid_png_path)
    return summary_df


if __name__ == "__main__":
    run_eda()
