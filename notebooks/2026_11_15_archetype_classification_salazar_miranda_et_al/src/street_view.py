"""Check and download Google Street View images by panorama id and heading, as Salazar-Miranda and Talen did.

Metadata requests are free. Image requests are billed, so we only request the images of panoramas that still exist.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
IMAGE_URL = "https://maps.googleapis.com/maps/api/streetview"
IMAGE_SIZE = "400x400"
FIELD_OF_VIEW = 90
PITCH = 0
PARALLEL_REQUESTS = 8


def panorama_exists(panoid: str, api_key: str, session: requests.Session) -> bool:
    try:
        metadata = session.get(METADATA_URL, params={"pano": panoid, "key": api_key}, timeout=30).json()
    except requests.RequestException:
        return False
    return metadata.get("status") == "OK"


def find_existing_panoramas(panoids: list[str], api_key: str) -> dict[str, bool]:
    unique_panoids = list(dict.fromkeys(panoids))
    with requests.Session() as session, ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        exists = pool.map(lambda panoid: panorama_exists(panoid, api_key, session), unique_panoids)
        return dict(zip(unique_panoids, exists))


def download_street_view_image(panoid: str, heading: int, path: Path, api_key: str, session: requests.Session) -> str:
    if path.exists():
        return "already downloaded"
    parameters = {
        "pano": panoid,
        "heading": heading,
        "size": IMAGE_SIZE,
        "fov": FIELD_OF_VIEW,
        "pitch": PITCH,
        "return_error_code": "true",
        "key": api_key,
    }
    try:
        response = session.get(IMAGE_URL, params=parameters, timeout=30)
    except requests.RequestException:
        return "request failed"
    if response.status_code != 200:
        return f"no image (HTTP {response.status_code})"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return "downloaded"


def image_path(dataset_path: Path, image: pd.Series) -> Path:
    return dataset_path/image["split"]/image["typology"]/f"{image['panoid']}_{image['heading']}.jpg"


def download_dataset_images(images: pd.DataFrame, dataset_path: Path, api_key: str) -> pd.Series:
    """Download every image of the table into dataset_path/<split>/<typology>/ and return what happened to each one."""
    rows = [image for _, image in images.iterrows()]
    with requests.Session() as session, ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        outcomes = pool.map(
            lambda image: download_street_view_image(
                image["panoid"], image["heading"], image_path(dataset_path, image), api_key, session
            ),
            rows,
        )
        return pd.Series(list(outcomes), index=images.index)
