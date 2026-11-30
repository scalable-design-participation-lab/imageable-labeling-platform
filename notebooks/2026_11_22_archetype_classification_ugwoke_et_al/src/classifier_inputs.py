"""Describe the 20 inputs of the classifier: what each one measures, and the dataset and attribute it comes from."""

import pandas as pd

MATERIAL_SOURCE = "Imageable results, material_percentages"
MATERIAL_MEASURE = "share of the photo of the building, out of the area that the 10 material classes cover"
ACS_RACE_SOURCE = "ACS 2022, table B03002"

INPUTS = {
    "height_meters": {"input": "height", "what it measures": "height of the building (m)", "dataset and attribute": "Imageable footprints, height_meters"},
    "footprint_area": {"input": "footprint area", "what it measures": "area of the footprint (m²)", "dataset and attribute": "Imageable footprints, area of the polygon"},
    "mean_distance_to_neighbors": {"input": "distance to neighbours", "what it measures": "mean distance to the neighbouring buildings (m)", "dataset and attribute": "Imageable results, mean_distance_to_neighbors"},
    "concrete": {"input": "concrete", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "metal": {"input": "metal", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "glass": {"input": "glass", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "plastic": {"input": "plastic", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "asphalt": {"input": "asphalt", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "brick": {"input": "brick", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "human_body": {"input": "person", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "wood": {"input": "wood", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "plaster": {"input": "plaster", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "leaf": {"input": "vegetation", "what it measures": MATERIAL_MEASURE, "dataset and attribute": MATERIAL_SOURCE},
    "median_household_income": {"input": "median household income", "what it measures": "median household income of the block group ($)", "dataset and attribute": "ACS 2022, table B19013"},
    "median_age": {"input": "median age", "what it measures": "median age of the residents of the block group (years)", "dataset and attribute": "ACS 2022, table B01002"},
    "white_percent": {"input": "White residents", "what it measures": "non-Hispanic White residents of the block group (%)", "dataset and attribute": ACS_RACE_SOURCE},
    "black_percent": {"input": "Black residents", "what it measures": "non-Hispanic Black residents of the block group (%)", "dataset and attribute": ACS_RACE_SOURCE},
    "asian_percent": {"input": "Asian residents", "what it measures": "non-Hispanic Asian residents of the block group (%)", "dataset and attribute": ACS_RACE_SOURCE},
    "hispanic_or_latino_percent": {"input": "Hispanic or Latino residents", "what it measures": "Hispanic or Latino residents of any race in the block group (%)", "dataset and attribute": ACS_RACE_SOURCE},
    "bachelor_or_more_percent": {"input": "bachelor's degree or more", "what it measures": "residents of the block group aged 25 or more with a bachelor's degree or more (%)", "dataset and attribute": "ACS 2022, table B15003"},
}


def get_inputs_table()-> pd.DataFrame:
    return pd.DataFrame(list(INPUTS.values())).set_index("input")


def get_input_name(feature: str)-> str:
    return INPUTS[feature]["input"]
