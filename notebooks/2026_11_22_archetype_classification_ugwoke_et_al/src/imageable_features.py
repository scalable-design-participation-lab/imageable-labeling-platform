"""Read what Imageable measured for the Boston buildings: the distance to their neighbours, their facade materials and their photos."""

import ast
from pathlib import Path

import geopandas as gpd
import pandas as pd

BUILDINGS_PER_BATCH = 1000
NUMBER_OF_BATCHES = 10
BATCH_COLUMNS = ["building_id", "mean_distance_to_neighbors", "material_percentages"]
#The 10 segmentation classes that the Imageable models use as inputs
MATERIALS = ["concrete", "metal", "glass", "plastic", "asphalt", "brick", "human_body", "wood", "plaster", "leaf"]
#Classes that cover a building in a photo. Metal is left out, because in a street photo it is mostly cars
BUILDING_MATERIALS = ["concrete", "glass", "plastic", "brick", "wood", "plaster", "ceramic"]
GROUND_MATERIALS = ["asphalt", "road_marking", "grass", "sand", "gravel", "cobblestone"]


def get_batch_range(batch: int)-> dict:
    #The Drive names the batches 1 - 1000, 1000 - 2000, 2000 - 3000, and so on
    first_building = batch*BUILDINGS_PER_BATCH
    if(batch == 0):
        first_building = 1
    last_building = (batch + 1)*BUILDINGS_PER_BATCH
    return {"first": first_building, "last": last_building}


def get_batch_folder(
    boston_path: Path,
    batch: int
    )-> Path:
    batch_range = get_batch_range(batch)
    return boston_path/f"Images {batch_range['first']} - {batch_range['last']}"


def get_batch_file(
    boston_path: Path,
    batch: int
    )-> Path:
    batch_range = get_batch_range(batch)
    folder = get_batch_folder(
        boston_path = boston_path,
        batch = batch
    )
    return folder/f"building_data_{batch_range['first']}_{batch_range['last']}.geojson"


def read_material_percentages(material_percentages: str | None)-> dict:
    """Return the share of the photo that each segmentation class covers. The shares of all the classes add up to 1."""
    materials = {}
    if(isinstance(material_percentages, str)):
        materials = ast.literal_eval(material_percentages)
    #Imageable sometimes nests the shares under a "percentages" key, written again as a string
    if(isinstance(materials, dict) and "percentages" in materials):
        materials = materials["percentages"]
    if(isinstance(materials, str)):
        materials = ast.literal_eval(materials)
    if(not isinstance(materials, dict)):
        return {}
    return materials


def get_share_of_classes(
    materials: dict,
    classes: list
    )-> float | None:
    if(len(materials) == 0):
        return None
    total = 0.0
    n_classes = len(classes)
    for i in range(0, n_classes):
        value = materials.get(classes[i])
        if(isinstance(value, (int, float))):
            total = total + float(value)
    return total


def get_material_shares(material_percentages: str | None)-> dict:
    """Return the share of each of the 10 input classes, out of the part of the photo that the 10 classes cover together."""
    materials = read_material_percentages(material_percentages)
    total = get_share_of_classes(
        materials = materials,
        classes = MATERIALS
    )
    if(total is None or total == 0):
        return {}
    shares = {}
    n_materials = len(MATERIALS)
    for i in range(0, n_materials):
        material = MATERIALS[i]
        value = materials.get(material)
        if(isinstance(value, (int, float))):
            shares[material] = float(value)/total
    return shares


def read_imageable_results(boston_path: Path)-> pd.DataFrame:
    batches = []
    for batch in range(0, NUMBER_OF_BATCHES):
        batch_file = get_batch_file(
            boston_path = boston_path,
            batch = batch
        )
        batch_results = gpd.read_file(
            filename = batch_file,
            columns = BATCH_COLUMNS,
            ignore_geometry = True
        )
        batches.append(batch_results)
    results = pd.concat(
        objs = batches,
        ignore_index = True
    )
    material_shares = pd.DataFrame(
        data = [get_material_shares(x) for x in results["material_percentages"]],
        columns = MATERIALS
    )
    all_materials = [read_material_percentages(x) for x in results["material_percentages"]]
    results["building_share_of_photo"] = [get_share_of_classes(materials = x, classes = BUILDING_MATERIALS) for x in all_materials]
    results["ground_share_of_photo"] = [get_share_of_classes(materials = x, classes = GROUND_MATERIALS) for x in all_materials]
    return pd.concat(
        objs = [results[["building_id", "mean_distance_to_neighbors", "building_share_of_photo", "ground_share_of_photo"]], material_shares],
        axis = 1
    )


def get_image_path(
    boston_path: Path,
    building_id: str
    )-> Path:
    #Photo building_N sits in the folder of its batch of 1,000 buildings
    building_number = int(building_id.split("_")[-1])
    batch = (building_number - 1)//BUILDINGS_PER_BATCH
    folder = get_batch_folder(
        boston_path = boston_path,
        batch = batch
    )
    return folder/building_id/"image.jpg"


def has_photo(image_path: Path)-> bool:
    #Buildings without a Street View image have an empty photo file on the Drive
    return image_path.exists() and image_path.stat().st_size > 0
