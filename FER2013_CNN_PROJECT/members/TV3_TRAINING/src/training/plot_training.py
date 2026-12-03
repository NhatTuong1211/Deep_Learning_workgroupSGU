
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():

    # Duong dan project
    project_root = Path(__file__).resolve().parents[2]

    # Duong dan file lich su
    history_path = (
        project_root
        / "results"
        / "training"
        / "training_history.csv"
    )

    # Thu muc luu bieu do
    output_dir = (
        project_root
        / "results"
        / "training"
        / "plots"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Doc lich su training
    df = pd.read_csv(history_path)

    print("Training history loaded successfully!")
    print(df.head())
    print("\nTotal epochs:", len(df))

    
    # 1. LOSS CURVE
    plt.figure(figsize=(10, 6))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "loss_curve.png",
        dpi=300
    )

    plt.show()

    
    # 2. ACCURACY CURVE
    plt.figure(figsize=(10, 6))

    plt.plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        label="Train Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["val_accuracy"] * 100,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "accuracy_curve.png",
        dpi=300
    )

    plt.show()

    print("\nPlots saved successfully!")
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
