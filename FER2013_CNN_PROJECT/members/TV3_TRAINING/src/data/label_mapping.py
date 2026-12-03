"""Quy ước ánh xạ nhãn cảm xúc cho FER2013 (0..6)."""

from typing import Dict, List

EMOTION_LABELS: Dict[int, str] = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

CLASS_NAMES: List[str] = [EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))]
IDX_TO_LABEL: Dict[int, str] = dict(EMOTION_LABELS)
LABEL_TO_IDX: Dict[str, int] = {name: idx for idx, name in IDX_TO_LABEL.items()}
NUM_CLASSES: int = len(CLASS_NAMES)


def idx_to_emotion(idx: int) -> str:
    """Chuyển chỉ số lớp (0..6) sang tên cảm xúc."""
    if idx not in IDX_TO_LABEL:
        raise ValueError(f"Nhãn cảm xúc không hợp lệ: {idx}. Kỳ vọng nằm trong 0..{NUM_CLASSES - 1}.")
    return IDX_TO_LABEL[idx]


def emotion_to_idx(label: str) -> int:
    """Chuyển tên cảm xúc sang chỉ số lớp (0..6)."""
    if label not in LABEL_TO_IDX:
        raise ValueError(f"Tên cảm xúc không hợp lệ: '{label}'. Hợp lệ: {CLASS_NAMES}.")
    return LABEL_TO_IDX[label]
