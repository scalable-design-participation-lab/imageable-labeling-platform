"""Decide whether a Street View photo shows a building, so that the figures never show the ground, the sky, a blur or an inside."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.imageable_features import has_photo

GOOGLE_SOURCE = "© Google"
MIN_BUILDING_SHARE_OF_PHOTO = 0.25
MAX_GROUND_SHARE_OF_PHOTO = 0.40
#The middle of the photo is cut into squares of 32 by 32 pixels
BLOCK_SIZE = 32
#A square is blurred when the variance of its Laplacian is below 10
MAX_VARIANCE_OF_BLURRED_BLOCK = 10
MAX_BLURRED_SHARE_OF_CENTER = 0.10


def read_photo_source(image_path: Path)-> str | None:
    #The metadata.json next to each photo says who took it: "© Google", or the person who uploaded a photo sphere
    metadata_path = image_path.parent/"metadata.json"
    if(not metadata_path.exists()):
        return None
    return json.loads(metadata_path.read_text()).get("source")


def get_blurred_share_of_center(image_path: Path)-> float:
    """Return the share of the middle of the photo that is blurred. Google blurs a house when its owner asks for it."""
    #The Laplacian of a pixel is how much it differs from its four neighbours, so it needs one gray value per pixel
    gray = np.array(Image.open(image_path).convert("L"), dtype = float)
    laplacian = 4*gray[1:-1, 1:-1] - gray[0:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, 0:-2] - gray[1:-1, 2:]
    #The middle half of the photo in both directions, where Imageable points the camera at the building
    height = laplacian.shape[0]
    width = laplacian.shape[1]
    center = laplacian[height//4:3*height//4, width//4:3*width//4]
    n_block_rows = center.shape[0]//BLOCK_SIZE
    n_block_columns = center.shape[1]//BLOCK_SIZE
    n_blurred_blocks = 0
    for row in range(0, n_block_rows):
        for column in range(0, n_block_columns):
            block = center[row*BLOCK_SIZE:(row + 1)*BLOCK_SIZE, column*BLOCK_SIZE:(column + 1)*BLOCK_SIZE]
            if(block.var() < MAX_VARIANCE_OF_BLURRED_BLOCK):
                n_blurred_blocks = n_blurred_blocks + 1
    return n_blurred_blocks/(n_block_rows*n_block_columns)


def shows_a_building(
    image_path: Path,
    building_share_of_photo: float,
    ground_share_of_photo: float
    )-> bool:
    """Return whether Google took the photo, building materials cover a quarter of it, the ground at most 40 %, and a blur at most 10 % of its middle."""
    if(not has_photo(image_path)):
        return False
    if(pd.isna(building_share_of_photo) or building_share_of_photo < MIN_BUILDING_SHARE_OF_PHOTO):
        return False
    if(pd.isna(ground_share_of_photo) or ground_share_of_photo > MAX_GROUND_SHARE_OF_PHOTO):
        return False
    if(read_photo_source(image_path) != GOOGLE_SOURCE):
        return False
    return get_blurred_share_of_center(image_path) <= MAX_BLURRED_SHARE_OF_CENTER
