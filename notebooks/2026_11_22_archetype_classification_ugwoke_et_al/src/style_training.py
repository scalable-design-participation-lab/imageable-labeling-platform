"""Train one classifier that predicts the style of a house from its height, its footprint, its facade and its block group.

model_training.qmd imports the settings from here, and the Explorer job runs this file from the run folder:

    python -m src.style_training <buildings file> <classifiers folder> <model key>
"""

import sys
from pathlib import Path

import geopandas as gpd
import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from xgboost import XGBClassifier

from src.imageable_features import MATERIALS

BUILDING_FEATURES = ["height_meters", "footprint_area", "mean_distance_to_neighbors"] + MATERIALS
SOCIODEMOGRAPHIC_FEATURES = [
    "median_household_income",
    "median_age",
    "white_percent",
    "black_percent",
    "asian_percent",
    "hispanic_or_latino_percent",
    "bachelor_or_more_percent",
]
FEATURES = BUILDING_FEATURES + SOCIODEMOGRAPHIC_FEATURES
MIN_HOUSES_PER_STYLE = 50

TEST_SHARE = 0.2
OPTIMIZATION_ROUNDS = 30
FOLDS = 5
SEED = 0
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "xgboost": "XGBoost",
}
TREE_SETTINGS = {
    "n_estimators": Integer(100, 600),
    "max_depth": Integer(2, 30),
    "min_samples_leaf": Integer(1, 10),
    "max_features": Real(0.1, 1.0),
}
XGBOOST_SETTINGS = {
    "n_estimators": Integer(100, 600),
    "max_depth": Integer(2, 10),
    "learning_rate": Real(0.01, 0.3, prior = "log-uniform"),
    "subsample": Real(0.5, 1.0),
    "colsample_bytree": Real(0.5, 1.0),
}


def get_styles_to_classify(houses: pd.DataFrame)-> list:
    """Return the styles with at least 50 houses, from the most common to the least common."""
    counts = houses["style"].value_counts()
    return list(counts[counts >= MIN_HOUSES_PER_STYLE].index)


def read_labelled_houses(buildings_path: Path)-> dict:
    """Return the houses whose style has at least 50 houses, and the list of those styles."""
    buildings = gpd.read_file(buildings_path).set_index("building_id")
    houses = buildings[buildings["style"].notna()]
    styles = get_styles_to_classify(houses)
    return {
        "houses": houses[houses["style"].isin(styles)],
        "styles": styles,
    }


def split_houses(houses: pd.DataFrame)-> dict:
    training_ids, test_ids = train_test_split(
        list(houses.index),
        test_size = TEST_SHARE,
        stratify = houses["style"],
        random_state = SEED
    )
    return {"training_ids": training_ids, "test_ids": test_ids}


def get_classifier_and_settings(model_key: str)-> dict:
    if(model_key == "random_forest"):
        return {"classifier": RandomForestClassifier(random_state = SEED, n_jobs = -1), "settings": TREE_SETTINGS}
    if(model_key == "extra_trees"):
        return {"classifier": ExtraTreesClassifier(random_state = SEED, n_jobs = -1), "settings": TREE_SETTINGS}
    if(model_key == "xgboost"):
        return {"classifier": XGBClassifier(random_state = SEED, n_jobs = -1), "settings": XGBOOST_SETTINGS}
    raise ValueError(f"There is no classifier called {model_key}. The keys are {list(MODEL_NAMES)}.")


def train_classifier(
    buildings_path: Path,
    classifiers_path: Path,
    model_key: str
    )-> None:
    output_path = classifiers_path/f"{model_key}.joblib"
    if(output_path.exists()):
        return
    labelled = read_labelled_houses(buildings_path)
    split = split_houses(labelled["houses"])
    training_houses = labelled["houses"].loc[split["training_ids"]]

    #We fill a missing input with the median of the training houses, and we keep the medians for the test
    medians = training_houses[FEATURES].median()
    training_features = training_houses[FEATURES].fillna(medians)
    training_labels = pd.Categorical(
        values = training_houses["style"],
        categories = labelled["styles"]
    ).codes

    classifier_and_settings = get_classifier_and_settings(model_key)
    search = BayesSearchCV(
        estimator = classifier_and_settings["classifier"],
        search_spaces = classifier_and_settings["settings"],
        n_iter = OPTIMIZATION_ROUNDS,
        cv = FOLDS,
        random_state = SEED
    )
    search.fit(
        X = training_features,
        y = training_labels
    )

    if(not classifiers_path.exists()):
        classifiers_path.mkdir(parents = True)
    #We write to a temporary file first, so that a killed job never leaves a half-written classifier
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    joblib.dump(
        value = {
            "search": search,
            "styles": labelled["styles"],
            "medians": medians,
            "training_ids": split["training_ids"],
            "test_ids": split["test_ids"],
        },
        filename = temporary_path
    )
    temporary_path.rename(output_path)


if __name__ == "__main__":
    train_classifier(
        buildings_path = Path(sys.argv[1]),
        classifiers_path = Path(sys.argv[2]),
        model_key = sys.argv[3]
    )
