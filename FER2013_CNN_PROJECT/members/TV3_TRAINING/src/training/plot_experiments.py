from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUMMARY_PATH = PROJECT_ROOT / "experiments" / "experiment_summary.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "training" / "plots"
OUTPUT_PATH = OUTPUT_DIR / "experiment_comparison.png"


def main():
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay: {SUMMARY_PATH}")

    df = pd.read_csv(SUMMARY_PATH)

    required_columns = [
        "Experiment_ID",
        "val_accuracy",
        "best_epoch",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Thieu cot {column} trong experiment_summary.csv")

    df = df.sort_values("Experiment_ID").copy()
    df["val_accuracy"] = pd.to_numeric(df["val_accuracy"])
    df["best_epoch"] = pd.to_numeric(df["best_epoch"])

    # So epoch da chay cua tung thuc nghiem
    epoch_counts = {
        "E01": 30,
        "E02": 5,
        "E03": 5,
        "E04": 5,
        "E05": 5,
        "E06": 5,
    }

    df["epochs"] = df["Experiment_ID"].map(epoch_counts)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = [
        f"{row.Experiment_ID}\n({int(row.epochs)} epochs)"
        for row in df.itertuples()
    ]

    values = df["val_accuracy"] * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(labels, values)

    ax.set_title(
        "Validation Accuracy Comparison (E01-E06)",
        fontsize=14,
        fontweight="bold"
    )
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

    fig.text(
        0.5,
        0.01,
        "Note: E01 was trained for 30 epochs; E02-E06 were screening runs of 5 epochs.",
        ha="center",
        fontsize=9
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print("Da tao bieu do thanh cong:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
