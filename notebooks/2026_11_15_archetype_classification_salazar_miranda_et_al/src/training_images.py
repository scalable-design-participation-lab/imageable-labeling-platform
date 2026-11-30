"""Choose the Street View images that teach the typology classifier.

Salazar-Miranda and Talen released the predictions of their YOLOv9 detector for every building it found in
Chicago, but not the boxes that their research assistant drew. We take their prediction as the typology of an
image when the detector saw buildings of one typology only in that image.
"""

import pandas as pd

TYPOLOGIES = [
    "Courtyard_building",
    "Duplex",
    "Multiplex",
    "Other",
    "Side_by_Side_Duplex",
    "Stacked_Fourplex",
    "Stacked_Triplex",
    "Town_house",
]
MIDDLE_HOUSING_TYPOLOGIES = [typology for typology in TYPOLOGIES if typology != "Other"]
TYPOLOGY_NAMES = {
    "Courtyard_building": "Courtyard",
    "Duplex": "Stacked duplex",
    "Multiplex": "Multiplex",
    "Side_by_Side_Duplex": "Side-by-side duplex",
    "Stacked_Fourplex": "Stacked fourplex",
    "Stacked_Triplex": "Stacked triplex",
    "Town_house": "Townhouse",
    "Other": "Other",
}
PANORAMA_IMAGE_NAME = r"^(?P<panoid>[A-Za-z0-9_-]{22})_(?P<heading>0|90|180|270)_jpe?g"


def summarize_detections_per_image(detections: pd.DataFrame) -> pd.DataFrame:
    image_names = detections["image_path"].str.rsplit("/", n=1).str[-1]
    probability_columns = [f"prob_{typology}" for typology in TYPOLOGIES]
    detections = detections.assign(
        heading=image_names.str.extract(r"_(\d+)\.jpg$", expand=False).astype(int),
        typology_probability=detections[probability_columns].max(axis=1),
    )
    images = detections.groupby(["panoid", "heading"]).agg(
        typology=("top_class", "first"),
        number_of_buildings=("box_id", "size"),
        number_of_typologies=("top_class", "nunique"),
        highest_confidence=("confidence", "max"),
        lowest_typology_probability=("typology_probability", "min"),
    )
    return images.reset_index()


def select_images_of_a_single_typology(
    images: pd.DataFrame,
    max_buildings: int,
    min_confidence: float,
    min_typology_probability: float,
) -> pd.DataFrame:
    single_typology = (
        (images["number_of_buildings"] <= max_buildings)
        & (images["number_of_typologies"] == 1)
        & (images["highest_confidence"] >= min_confidence)
        & (images["lowest_typology_probability"] >= min_typology_probability)
    )
    return images[single_typology]


def read_test_images(validations: pd.DataFrame) -> pd.DataFrame:
    """Return the test images of the paper that carry a panorama id, when all their boxes share one typology."""
    image_names = validations["panoid"].str.extract(PANORAMA_IMAGE_NAME)
    boxes = validations.assign(panoid=image_names["panoid"], heading=image_names["heading"]).dropna(subset=["panoid"])
    images = boxes.groupby(["panoid", "heading"])["act_class"].agg(["nunique", "first"]).reset_index()
    single_typology = images[images["nunique"] == 1].rename(columns={"first": "typology"})
    return single_typology[["panoid", "heading", "typology"]].astype({"heading": int})


def shuffle_candidates_per_typology(candidates: pd.DataFrame, max_candidates: dict, seed: int) -> pd.DataFrame:
    shuffled = candidates.sample(frac=1, random_state=seed)
    rank_within_typology = shuffled.groupby("typology").cumcount()
    return shuffled[rank_within_typology < shuffled["typology"].map(max_candidates)]


def take_first_available_per_typology(candidates: pd.DataFrame, images_per_typology: dict) -> pd.DataFrame:
    available = candidates[candidates["available"]]
    rank_within_typology = available.groupby("typology").cumcount()
    return available[rank_within_typology < available["typology"].map(images_per_typology)]


def split_train_and_validation(images: pd.DataFrame, validation_share: float, seed: int) -> pd.DataFrame:
    validation = images.groupby("typology").sample(frac=validation_share, random_state=seed)
    split = pd.Series("train", index=images.index).where(~images.index.isin(validation.index), "val")
    return images.assign(split=split)
