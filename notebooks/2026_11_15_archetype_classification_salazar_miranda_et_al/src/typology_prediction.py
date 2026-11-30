"""Apply the trained typology classifier to images, and build the two middle housing measures of the paper."""

from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from src.typology_training import IMAGE_SIZE

IMAGES_PER_CALL = 32


def predict_typology_probabilities(model: YOLO, image_paths: list[Path], device: str) -> pd.DataFrame:
    """Return one row per image with the probability of each typology, in the order of image_paths."""
    typologies = [model.names[i] for i in range(len(model.names))]
    probabilities = []
    for start in range(0, len(image_paths), IMAGES_PER_CALL):
        chunk = [str(path) for path in image_paths[start:start + IMAGES_PER_CALL]]
        results = model.predict(source=chunk, imgsz=IMAGE_SIZE, device=device, verbose=False)
        probabilities.extend(result.probs.data.cpu().numpy() for result in results)
    return pd.DataFrame(probabilities, columns=typologies)


def most_probable_typology(probabilities: pd.DataFrame) -> pd.Series:
    return probabilities.idxmax(axis=1)


def middle_housing_probability(probabilities: pd.DataFrame) -> pd.Series:
    return 1 - probabilities["Other"]
