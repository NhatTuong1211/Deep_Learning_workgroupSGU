import json
import torch
from pathlib import Path

from src.models.model_config import get_default_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pth"
OUTPUT_PATH = PROJECT_ROOT / "checkpoints" / "best_config.json"


def make_serializable(obj):
    if isinstance(obj, torch.device):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {key: make_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(value) for value in obj]
    return obj


def main():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model_config = get_default_config().to_dict()
    training_config = checkpoint["config"]

    best_config = {
        "experiment_id": "E01",
        "model_version": "v1.0",
        "checkpoint_path": "checkpoints/best_model.pth",
        "best_epoch": int(checkpoint["epoch"]),
        "best_val_accuracy": float(checkpoint["best_val_accuracy"]),
        "model_config": model_config,
        "training_config": make_serializable(training_config),
        "class_mapping": {
            "0": "Angry",
            "1": "Disgust",
            "2": "Fear",
            "3": "Happy",
            "4": "Sad",
            "5": "Surprise",
            "6": "Neutral"
        },
        "input_format": {
            "channels": 1,
            "height": 48,
            "width": 48
        }
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(best_config, f, indent=4, ensure_ascii=False)

    print("Da tao best_config.json thanh cong!")
    print("Best epoch:", best_config["best_epoch"])
    print("Best validation accuracy:", best_config["best_val_accuracy"])
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
