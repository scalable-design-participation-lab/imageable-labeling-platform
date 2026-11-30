"""Train the typology classifier on the Street View images of the typology dataset.

The notebook model_training.qmd imports the settings from here, and the Explorer job runs this file:

    python typology_training.py <dataset folder> <runs folder> <device>
"""

import sys
from pathlib import Path

from ultralytics import YOLO

PRETRAINED_MODEL = "yolo11m-cls.pt"
EPOCHS = 60
IMAGE_SIZE = 384
BATCH_SIZE = 64
PATIENCE = 15
SEED = 0
RUN_NAME = "typology_classifier"


def train_typology_classifier(dataset_path: Path, runs_path: Path, device: str) -> None:
    model = YOLO(PRETRAINED_MODEL)
    model.train(
        data=str(dataset_path),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        seed=SEED,
        deterministic=True,
        device=device,
        project=str(runs_path),
        name=RUN_NAME,
        exist_ok=True,
    )


if __name__ == "__main__":
    train_typology_classifier(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
