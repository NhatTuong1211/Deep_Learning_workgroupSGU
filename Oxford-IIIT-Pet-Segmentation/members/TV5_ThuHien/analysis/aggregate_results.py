"""Tổng hợp tự động kết quả thực nghiệm E0–E4 toàn nhóm (TV5 - Thu Hiền, Gate 5).

Chức năng:
1. Tự động đọc train_log.csv và test_metrics.json từ 3 seeds (42, 123, 2026) của E0–E4
   (hỗ trợ cả quy ước thư mục `run{i}_seed{seed}` của E0–E3 và `seed_{seed}` của E4).
2. Đối chiếu chéo với multi_run_summary.csv (nếu có) để phát hiện sai lệch số liệu.
3. Xuất bảng chuẩn duy nhất `results/csv/all_models_summary.csv`, bảng chi tiết từng seed
   `results/csv/all_models_per_seed.csv`, và bảng truy vết nguồn `results/csv/source_audit_table.csv`.
4. Xuất bộ biểu đồ tổng hợp toàn nhóm vào `results/figures/summary/`:
   - `all_models_metrics_bar.png`: So sánh mIoU, IoU Pet, IoU BG, Dice Pet (Mean ± Std).
   - `all_models_convergence_curves.png`: Đường cong Train/Val Loss, Val mIoU theo Epoch & Thời gian thực.
   - `all_models_efficiency_tradeoff.png`: So sánh Params, VRAM, Latency và đánh đổi Latency vs Test mIoU.
5. Nếu máy có sẵn dữ liệu ảnh gốc và các checkpoint seed 42, xuất thêm lưới ảnh dự đoán chung
   `results/predictions/summary/all_models_qualitative_grid_seed42.png`.

Cách chạy từ thư mục gốc Oxford-IIIT-Pet-Segmentation:
    python members/TV5_ThuHien/analysis/aggregate_results.py
    python members/TV5_ThuHien/analysis/aggregate_results.py --strict   # Bắt buộc đủ cả 5 mô hình E0–E4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "shared",
    REPO_ROOT / "members" / "TV2_HaiYen" / "code",
    REPO_ROOT / "members" / "TV3_PhuongUyen" / "code",
    REPO_ROOT / "members" / "TV4_NhatTuong" / "code",
    REPO_ROOT / "members" / "TV5_ThuHien" / "code",
):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

SEEDS = [42, 123, 2026]
THRESHOLDS = [0.85, 0.90]

# Thứ tự chuẩn E0 -> E4 toàn dự án
EXPERIMENT_SPECS = [
    {
        "model_id": "E0",
        "folder": "E0_Baseline",
        "display_name": "E0 · Baseline CNN",
        "encoder_init": "Random",
        "skip_or_neck": "Không",
        "rq_role": "RQ1",
        "color": "#4C78A8",
        "linestyle": "-.",
    },
    {
        "model_id": "E1",
        "folder": "E1_UNet_Pretrained",
        "display_name": "E1 · U-Net Pretrained",
        "encoder_init": "ImageNet",
        "skip_or_neck": "Có (4 skip)",
        "rq_role": "RQ1, RQ2, RQ3 (Tham chiếu)",
        "color": "#1F77B4",
        "linestyle": "-",
    },
    {
        "model_id": "E2",
        "folder": "E2_UNet_NoSkip",
        "display_name": "E2 · U-Net No-Skip",
        "encoder_init": "ImageNet",
        "skip_or_neck": "Không",
        "rq_role": "RQ2",
        "color": "#D62728",
        "linestyle": "--",
    },
    {
        "model_id": "E3",
        "folder": "E3_UNet_Random",
        "display_name": "E3 · U-Net Random Enc",
        "encoder_init": "Random",
        "skip_or_neck": "Có (4 skip)",
        "rq_role": "RQ3",
        "color": "#FF7F0E",
        "linestyle": ":",
    },
    {
        "model_id": "E4",
        "folder": "E4_DeepLabV3",
        "display_name": "E4 · DeepLabV3",
        "encoder_init": "ImageNet",
        "skip_or_neck": "ASPP",
        "rq_role": "RQ1",
        "color": "#2CA02C",
        "linestyle": "-",
    },
]


def resolve_run_dir(exp_dir: Path, idx: int, seed: int) -> Path | None:
    """Tìm thư mục run của 1 seed (hỗ trợ cả run{idx}_seed{seed} và seed_{seed})."""
    candidates = [
        exp_dir / f"run{idx}_seed{seed}",
        exp_dir / f"seed_{seed}",
        exp_dir / f"seed{seed}",
    ]
    for cand in candidates:
        if (cand / "train_log.csv").is_file() and (cand / "test_metrics.json").is_file():
            return cand
    return None


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def collect_experiments(strict: bool = False):
    exp_root = REPO_ROOT / "experiments"
    collected = []
    per_seed_rows = []
    audit_rows = []

    for spec in EXPERIMENT_SPECS:
        mid = spec["model_id"]
        exp_dir = exp_root / spec["folder"]
        run_dirs = {}
        missing = []
        for idx, seed in enumerate(SEEDS, start=1):
            rdir = resolve_run_dir(exp_dir, idx, seed)
            if rdir is None:
                missing.append(seed)
            else:
                run_dirs[seed] = rdir

        if missing:
            msg = f"[WARN] {mid} ({spec['folder']}): thiếu dữ liệu log/test của seed {missing} -> bỏ qua trong lần chạy này."
            if strict:
                raise FileNotFoundError(msg + " (Đang bật --strict bắt buộc đủ E0–E4)")
            print(msg)
            continue

        logs = {}
        tests = {}
        log_paths = []
        test_paths = []

        for seed in SEEDS:
            lp = run_dirs[seed] / "train_log.csv"
            tp = run_dirs[seed] / "test_metrics.json"
            df_log = pd.read_csv(lp)
            tm = json.loads(tp.read_text(encoding="utf-8"))
            logs[seed] = df_log
            tests[seed] = tm
            log_paths.append(rel(lp))
            test_paths.append(rel(tp))

            df_log_cum = df_log["epoch_time_sec"].cumsum() / 60.0
            hit85 = df_log.loc[df_log["val_mIoU"] >= 0.85]
            hit90 = df_log.loc[df_log["val_mIoU"] >= 0.90]
            ep85 = int(hit85["epoch"].iloc[0]) if len(hit85) else np.nan
            t85 = float(df_log_cum.loc[hit85.index[0]]) if len(hit85) else np.nan
            ep90 = int(hit90["epoch"].iloc[0]) if len(hit90) else np.nan
            t90 = float(df_log_cum.loc[hit90.index[0]]) if len(hit90) else np.nan

            per_seed_rows.append({
                "model_id": mid,
                "experiment": spec["folder"],
                "seed": seed,
                "best_epoch": int(tm.get("best_epoch", df_log.loc[df_log["val_mIoU"].idxmax(), "epoch"])),
                "best_val_mIoU": float(df_log["val_mIoU"].max()),
                "test_mIoU": float(tm["test_mIoU"]),
                "test_iou_pet": float(tm["test_iou_pet"]),
                "test_iou_bg": float(tm["test_iou_bg"]),
                "test_dice_pet": float(tm["test_dice_pet"]),
                "epoch_reach_0.85": ep85,
                "time_reach_0.85_min": t85,
                "epoch_reach_0.90": ep90,
                "time_reach_0.90_min": t90,
                "train_time_min": float(df_log["epoch_time_sec"].sum() / 60.0),
                "vram_train_peak_mb": float(df_log["vram_mb"].max()),
                "vram_eval_peak_mb": float(tm.get("peak_vram_mb", np.nan)),
                "inference_latency_ms": float(tm["inference_latency_ms"]),
                "params_million": float(tm["params_million"]),
                "model_size_mb": float(tm["model_size_mb"]),
                "device_name": str(tm.get("device_name", "")),
                "train_log_source": rel(lp),
                "test_metrics_source": rel(tp),
            })

        # Đối chiếu chéo với multi_run_summary.csv nếu thư mục thực nghiệm có sẵn file này
        mrs_path = exp_dir / "multi_run_summary.csv"
        if mrs_path.is_file():
            mrs_df = pd.read_csv(mrs_path)
            for idx, seed in enumerate(SEEDS):
                row_mrs = mrs_df[mrs_df["seed"] == seed].iloc[0] if "seed" in mrs_df.columns else mrs_df.iloc[idx]
                for k in ("test_mIoU", "test_iou_pet", "test_iou_bg", "test_dice_pet"):
                    diff = abs(float(row_mrs[k]) - float(tests[seed][k]))
                    if diff > 1e-5:
                        raise ValueError(
                            f"Phát hiện lệch số liệu tại {mid} seed {seed} ({k}): "
                            f"multi_run_summary.csv={row_mrs[k]} vs test_metrics.json={tests[seed][k]}"
                        )

        collected.append({
            "spec": spec,
            "run_dirs": run_dirs,
            "logs": logs,
            "tests": tests,
            "log_paths": log_paths,
            "test_paths": test_paths,
        })

    if not collected:
        raise RuntimeError("Không tìm thấy thực nghiệm nào có đủ 3 seeds trong experiments/.")

    df_seeds = pd.DataFrame(per_seed_rows)
    summary_rows = []

    for item in collected:
        spec = item["spec"]
        mid = spec["model_id"]
        sub = df_seeds[df_seeds["model_id"] == mid].sort_values("seed")
        log_src_joined = " ; ".join(item["log_paths"])
        test_src_joined = " ; ".join(item["test_paths"])

        def add_audit(metric_name: str, values: np.ndarray, agg_val, formula: str, src_files: str):
            raw_str = ", ".join(f"seed{s}={v:.6g}" if not np.isnan(v) else f"seed{s}=NA" for s, v in zip(SEEDS, values))
            audit_rows.append({
                "model_id": mid,
                "experiment": spec["folder"],
                "metric": metric_name,
                "aggregated_value": agg_val,
                "formula": formula,
                "per_seed_raw_values": raw_str,
                "source_files": src_files,
            })

        row = {
            "model_id": mid,
            "experiment": spec["folder"],
            "display_name": spec["display_name"],
            "encoder_init": spec["encoder_init"],
            "skip_or_neck": spec["skip_or_neck"],
            "rq_role": spec["rq_role"],
            "num_seeds": len(sub),
            "gpu_device": sub["device_name"].iloc[0],
        }

        for col in ("test_mIoU", "test_iou_pet", "test_iou_bg", "test_dice_pet"):
            vals = sub[col].to_numpy(dtype=float)
            m, sd = float(vals.mean()), float(vals.std(ddof=1))
            row[f"{col}_mean"] = round(m, 6)
            row[f"{col}_std"] = round(sd, 6)
            row[f"{col}_fmt"] = f"{m:.4f} ± {sd:.4f}"
            add_audit(f"{col}_mean_std", vals, row[f"{col}_fmt"], "mean ± sample_std (ddof=1, n=3)", test_src_joined)

        val_vals = sub["best_val_mIoU"].to_numpy(dtype=float)
        row["best_val_mIoU_mean"] = round(float(val_vals.mean()), 6)
        row["best_val_mIoU_std"] = round(float(val_vals.std(ddof=1)), 6)
        row["best_epoch_mean"] = round(float(sub["best_epoch"].mean()), 2)
        add_audit("best_val_mIoU_mean", val_vals, f"{val_vals.mean():.4f} ± {val_vals.std(ddof=1):.4f}", "max(val_mIoU) per seed -> mean ± std", log_src_joined)

        for thr in ("0.85", "0.90"):
            ep_vals = sub[f"epoch_reach_{thr}"].to_numpy(dtype=float)
            t_vals = sub[f"time_reach_{thr}_min"].to_numpy(dtype=float)
            valid_ep = ep_vals[~np.isnan(ep_vals)]
            valid_t = t_vals[~np.isnan(t_vals)]
            row[f"seeds_reach_{thr}"] = f"{len(valid_ep)}/3"
            row[f"epoch_reach_{thr}_mean"] = round(float(valid_ep.mean()), 2) if len(valid_ep) else np.nan
            row[f"time_reach_{thr}_min_mean"] = round(float(valid_t.mean()), 2) if len(valid_t) else np.nan
            add_audit(
                f"epoch_reach_{thr}",
                ep_vals,
                row[f"epoch_reach_{thr}_mean"] if len(valid_ep) else "Not reached",
                f"first epoch where val_mIoU >= {thr}",
                log_src_joined,
            )

        row["params_million"] = float(sub["params_million"].iloc[0])
        row["model_size_mb"] = float(sub["model_size_mb"].iloc[0])

        lat_vals = sub["inference_latency_ms"].to_numpy(dtype=float)
        row["latency_ms_mean"] = round(float(lat_vals.mean()), 2)
        row["latency_ms_std"] = round(float(lat_vals.std(ddof=1)), 2)
        add_audit("latency_ms_mean", lat_vals, f"{lat_vals.mean():.2f} ± {lat_vals.std(ddof=1):.2f}", "batch=1 latency mean ± std", test_src_joined)

        vram_tr = sub["vram_train_peak_mb"].to_numpy(dtype=float)
        row["vram_train_peak_mb"] = round(float(vram_tr.max()), 1)
        add_audit("vram_train_peak_mb", vram_tr, row["vram_train_peak_mb"], "max(vram_mb) across 3 seeds", log_src_joined)

        ttime = sub["train_time_min"].to_numpy(dtype=float)
        row["train_time_min_mean"] = round(float(ttime.mean()), 2)
        row["train_time_min_total_3runs"] = round(float(ttime.sum()), 2)
        add_audit("train_time_min_mean", ttime, row["train_time_min_mean"], "sum(epoch_time_sec)/60 -> mean across 3 seeds", log_src_joined)

        summary_rows.append(row)

    return collected, pd.DataFrame(summary_rows), df_seeds, pd.DataFrame(audit_rows)


def plot_summary_charts(collected: list, df_summary: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ cột so sánh 4 chỉ số chất lượng chính trên tập Test
    metrics = [
        ("test_mIoU", "Test mIoU"),
        ("test_iou_pet", "Test IoU (Pet)"),
        ("test_iou_bg", "Test IoU (Background)"),
        ("test_dice_pet", "Test Dice (Pet)"),
    ]
    n_models = len(df_summary)
    x = np.arange(len(metrics))
    width = min(0.16, 0.78 / max(n_models, 1))

    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    ymin = max(0.75, float(df_summary[[f"{m}_mean" for m, _ in metrics]].min().min()) - 0.035)
    for idx, item in enumerate(collected):
        spec = item["spec"]
        row = df_summary[df_summary["model_id"] == spec["model_id"]].iloc[0]
        means = [float(row[f"{m}_mean"]) for m, _ in metrics]
        stds = [float(row[f"{m}_std"]) for m, _ in metrics]
        offset = (idx - (n_models - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width * 0.92,
            yerr=stds,
            capsize=3,
            label=spec["display_name"],
            color=spec["color"],
            alpha=0.9,
        )
        for b, val in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                val + 0.0025,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
            )

    ax.set_ylim(ymin, 1.005)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Điểm số trên tập Test (Mean ± Std, 3 seeds)")
    ax.set_title("Tổng hợp chất lượng phân đoạn trên tập Test (1.103 ảnh, 3 seeds)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=min(n_models, 5), frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_dir / "all_models_metrics_bar.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Đường cong huấn luyện & hội tụ (Train Loss, Val Loss, Val mIoU theo Epoch & theo Thời gian thực)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    epochs = np.arange(1, 26)

    for item in collected:
        spec = item["spec"]
        logs = item["logs"]
        c, ls, lbl = spec["color"], spec["linestyle"], spec["display_name"]

        tr_mat = np.stack([logs[s]["train_loss"].to_numpy() for s in SEEDS], axis=0)
        vl_mat = np.stack([logs[s]["val_loss"].to_numpy() for s in SEEDS], axis=0)
        vm_mat = np.stack([logs[s]["val_mIoU"].to_numpy() for s in SEEDS], axis=0)
        tm_mat = np.stack([logs[s]["epoch_time_sec"].cumsum().to_numpy() / 60.0 for s in SEEDS], axis=0)

        for ax, mat, ylabel, title in [
            (axes[0, 0], tr_mat, "Train Loss", "Train Loss theo Epoch (TB ± Std 3 seeds)"),
            (axes[0, 1], vl_mat, "Validation Loss", "Validation Loss theo Epoch (TB ± Std 3 seeds)"),
            (axes[1, 0], vm_mat, "Validation mIoU", "Tốc độ hội tụ Val mIoU theo Epoch"),
        ]:
            mean_arr = mat.mean(axis=0)
            std_arr = mat.std(axis=0, ddof=1)
            ax.plot(epochs, mean_arr, color=c, linestyle=ls, linewidth=2.2, label=lbl)
            ax.fill_between(epochs, mean_arr - std_arr, mean_arr + std_arr, color=c, alpha=0.13)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.28)

        axes[1, 1].plot(tm_mat.mean(axis=0), vm_mat.mean(axis=0), color=c, linestyle=ls, linewidth=2.2, label=lbl)

    for ax in (axes[1, 0], axes[1, 1]):
        ax.axhline(0.85, color="#666666", linestyle=":", linewidth=1.2, label="Ngưỡng hội tụ 0.85")
        ax.axhline(0.90, color="#111111", linestyle="--", linewidth=1.1, label="Mốc chất lượng cao 0.90")

    axes[1, 1].set_xlabel("Thời gian huấn luyện tích lũy trung bình (phút)")
    axes[1, 1].set_ylabel("Validation mIoU")
    axes[1, 1].set_title("Tốc độ hội tụ Val mIoU theo Thời gian thực", fontsize=11, fontweight="bold")
    axes[1, 1].grid(True, alpha=0.28)

    axes[0, 0].legend(loc="upper right", fontsize=8.8)
    axes[1, 0].legend(loc="lower right", fontsize=8.3)
    plt.suptitle("Động học huấn luyện và tốc độ hội tụ giữa các mô hình", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "all_models_convergence_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Biểu đồ chi phí tính toán & đánh đổi Hiệu năng - Độ chính xác
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.2))
    labels = df_summary["model_id"].tolist()
    colors = [item["spec"]["color"] for item in collected]
    xpos = np.arange(len(labels))

    b1 = ax1.bar(xpos, df_summary["params_million"], color=colors, alpha=0.88, width=0.55)
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_ylabel("Số tham số (Triệu - M)")
    ax1.set_title("Kích thước mô hình (Params)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.28)
    for b, sz in zip(b1, df_summary["model_size_mb"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}M\n({sz:.1f}MB)", ha="center", va="bottom", fontsize=8.2)
    ax1.set_ylim(0, float(df_summary["params_million"].max()) * 1.24)

    b2 = ax2.bar(xpos, df_summary["vram_train_peak_mb"], color=colors, alpha=0.88, width=0.55)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_ylabel("Peak Train VRAM (MB)")
    ax2.set_title("Đỉnh bộ nhớ GPU khi huấn luyện (Batch=16, AMP)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.28)
    for b, tm in zip(b2, df_summary["train_time_min_mean"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{b.get_height():.0f} MB\n({tm:.1f} ph)", ha="center", va="bottom", fontsize=8.2)
    ax2.set_ylim(0, float(df_summary["vram_train_peak_mb"].max()) * 1.22)

    for _, row in df_summary.iterrows():
        c = next(it["spec"]["color"] for it in collected if it["spec"]["model_id"] == row["model_id"])
        sz_bubble = max(90.0, float(row["params_million"]) * 11.0)
        ax3.scatter(row["latency_ms_mean"], row["test_mIoU_mean"], s=sz_bubble, color=c, alpha=0.85, edgecolors="black", linewidth=1.1)
        ax3.annotate(
            f"{row['model_id']} ({row['test_mIoU_mean']:.4f})",
            (row["latency_ms_mean"], row["test_mIoU_mean"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )
    ax3.set_xlabel("Inference Latency trung bình (ms / ảnh, batch=1)")
    ax3.set_ylabel("Test mIoU (TB 3 seeds)")
    ax3.set_title("Đánh đổi Tốc độ suy luận vs Độ chính xác", fontsize=11, fontweight="bold")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "all_models_efficiency_tradeoff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _try_load_model_for_grid(model_id: str, ckpt_path: Path, device: torch.device):
    """Nạp checkpoint Seed 42 để vẽ lưới ảnh dự đoán chung E0–E4."""
    from inference import load_model

    if model_id in {"E0", "E1", "E2", "E3"}:
        return load_model(model_id, str(ckpt_path), device=str(device))

    # Hỗ trợ E4 (DeepLabV3 của TV3): thử shared.inference -> deeplabv3.py -> segmentation_models_pytorch
    try:
        return load_model("E4", str(ckpt_path), device=str(device))
    except Exception:
        pass

    tv3_file = REPO_ROOT / "members" / "TV3_PhuongUyen" / "code" / "deeplabv3.py"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = next((ckpt[k] for k in ("model_state_dict", "model_state", "state_dict") if isinstance(ckpt, dict) and k in ckpt), ckpt)

    if tv3_file.is_file():
        spec = importlib.util.spec_from_file_location("tv3_deeplabv3", tv3_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for builder_name in ("build_e4", "build_deeplabv3", "get_model"):
            if hasattr(mod, builder_name):
                m = getattr(mod, builder_name)()
                m.load_state_dict(state_dict)
                return m.to(device).eval()

    try:
        import segmentation_models_pytorch as smp

        for enc_name in ("resnet34", "resnet50"):
            try:
                m = smp.DeepLabV3(encoder_name=enc_name, encoder_weights=None, in_channels=3, classes=2)
                m.load_state_dict(state_dict)
                return m.to(device).eval()
            except Exception:
                continue
    except ImportError:
        pass

    return None


def try_generate_qualitative_grid(collected: list, out_dir: Path):
    """Vẽ lưới ảnh dự đoán chung trên 8 mẫu test cố định (nếu máy có ảnh gốc và checkpoint seed 42)."""
    from preprocessing import SynchronizedPetTransform, decode_trimap, find_raw_dirs, load_split_config

    raw_tuple = None
    for cand in (REPO_ROOT / "data" / "raw", REPO_ROOT / "data", REPO_ROOT.parent / "data", REPO_ROOT.parents[1] / "data"):
        if not cand.exists():
            continue
        try:
            raw_tuple = find_raw_dirs(str(cand))
            break
        except FileNotFoundError:
            continue

    if raw_tuple is None:
        print("[INFO] Không tìm thấy ảnh gốc Oxford-IIIT Pet trên máy -> bỏ qua bước vẽ lưới ảnh chung.")
        return

    images_dir, trimaps_dir = Path(raw_tuple[0]), Path(raw_tuple[1])
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    loaded_models = []
    for item in collected:
        mid = item["spec"]["model_id"]
        ckpt_path = item["run_dirs"][42] / "best_model.pth"
        if not ckpt_path.is_file():
            print(f"[INFO] Chưa tải {rel(ckpt_path)} về máy -> không đưa {mid} vào lưới ảnh dự đoán chung.")
            continue
        m = _try_load_model_for_grid(mid, ckpt_path, device)
        if m is not None:
            loaded_models.append((mid, item["spec"]["display_name"], m))
        else:
            print(f"[INFO] Chưa có loader kiến trúc cho {mid} -> bỏ qua {mid} trên lưới ảnh.")

    if len(loaded_models) < 2:
        print("[INFO] Cần ít nhất 2 checkpoint seed 42 trên máy để xuất lưới ảnh dự đoán chung.")
        return

    splits_dir = REPO_ROOT / "data" / "splits"
    cfg = load_split_config(str(splits_dir / "split_config.json"))
    tf = SynchronizedPetTransform(img_size=cfg["img_size"], mean=cfg["mean"], std=cfg["std"], is_train=False)
    mean_np = np.array(cfg["mean"], dtype=np.float32)
    std_np = np.array(cfg["std"], dtype=np.float32)

    vis_txt = splits_dir / "vis_samples.txt"
    if vis_txt.is_file():
        stems = [ln.strip() for ln in vis_txt.read_text(encoding="utf-8").splitlines() if ln.strip()][:8]
    else:
        stems = pd.read_csv(splits_dir / "test.csv")["stem"].astype(str).iloc[:8].tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = len(stems)
    n_cols = 2 + len(loaded_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.9 * n_cols, 2.85 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    headers = ["Ảnh gốc", "Ground Truth"] + [name for _, name, _ in loaded_models]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=10, fontweight="bold", pad=8)

    for r_idx, stem in enumerate(stems):
        img_path = images_dir / f"{stem}.jpg"
        try:
            with Image.open(img_path) as im:
                im.load()
                img_pil = im.convert("RGB")
        except OSError:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        raw_tm = np.array(Image.open(trimaps_dir / f"{stem}.png"))
        mk_pil = Image.fromarray(decode_trimap(raw_tm, policy=cfg["border_policy"]))
        x, y_t = tf(img_pil, mk_pil)
        gt = y_t.numpy().astype(bool)
        img_rgb = np.clip(x.numpy().transpose(1, 2, 0) * std_np + mean_np, 0.0, 1.0)

        axes[r_idx, 0].imshow(img_rgb)
        axes[r_idx, 0].set_ylabel(stem, fontsize=8.8, fontweight="bold")
        axes[r_idx, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)

        xb = x.unsqueeze(0).to(device)
        for m_idx, (_, _, model) in enumerate(loaded_models):
            with torch.no_grad():
                logits = model(xb)
                if isinstance(logits, dict):
                    logits = logits["out"]
                pred = logits.argmax(dim=1)[0].cpu().numpy().astype(bool)
            union = int((gt | pred).sum())
            iou_pet = float((gt & pred).sum() / union) if union > 0 else 1.0
            ax = axes[r_idx, 2 + m_idx]
            ax.imshow(pred, cmap="gray", vmin=0, vmax=1)
            ax.set_xlabel(f"Pet IoU = {iou_pet:.3f}", fontsize=8.3)

        for c in range(n_cols):
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    plt.suptitle("So sánh trực quan kết quả phân đoạn trên tập mẫu Test (Seed 42)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    grid_out = out_dir / "all_models_qualitative_grid_seed42.png"
    plt.savefig(grid_out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu lưới ảnh dự đoán chung tại: {rel(grid_out)}")


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả E0–E4 toàn nhóm (TV5).")
    parser.add_argument("--strict", action="store_true", help="Báo lỗi nếu thiếu bất kỳ mô hình nào trong E0–E4.")
    args = parser.parse_args()

    collected, df_summary, df_seeds, df_audit = collect_experiments(strict=args.strict)

    csv_dir = REPO_ROOT / "results" / "csv"
    fig_dir = REPO_ROOT / "results" / "figures" / "summary"
    pred_dir = REPO_ROOT / "results" / "predictions" / "summary"
    csv_dir.mkdir(parents=True, exist_ok=True)

    summary_path = csv_dir / "all_models_summary.csv"
    seeds_path = csv_dir / "all_models_per_seed.csv"
    audit_path = csv_dir / "source_audit_table.csv"

    df_summary.to_csv(summary_path, index=False)
    df_seeds.to_csv(seeds_path, index=False)
    df_audit.to_csv(audit_path, index=False)

    plot_summary_charts(collected, df_summary, fig_dir)
    try_generate_qualitative_grid(collected, pred_dir)

    cols_preview = [
        "model_id",
        "test_mIoU_fmt",
        "test_iou_pet_fmt",
        "test_dice_pet_fmt",
        "epoch_reach_0.85_mean",
        "epoch_reach_0.90_mean",
        "params_million",
        "latency_ms_mean",
        "vram_train_peak_mb",
    ]
    print("\n=== BẢNG TỔNG HỢP CÁC MÔ HÌNH HIỆN CÓ (Mean ± Std, 3 seeds) ===")
    print(df_summary[cols_preview].to_string(index=False))
    print(f"\n[OK] Đã xuất bảng tổng hợp : {rel(summary_path)}")
    print(f"[OK] Đã xuất chi tiết seed : {rel(seeds_path)}")
    print(f"[OK] Đã xuất bảng đối chiếu: {rel(audit_path)} ({len(df_audit)} dòng truy vết)")
    print(f"[OK] Đã xuất 3 biểu đồ vào : {rel(fig_dir)}/")


if __name__ == "__main__":
    main()
