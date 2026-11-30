"""Download public files once into data/, so that the notebooks always read the same copy."""

from pathlib import Path

import requests

CHUNK_SIZE = 1_000_000
TIMEOUT_SECONDS = 600


def download_if_missing(
    url: str,
    path: Path
    )-> Path:
    if(path.exists()):
        return path
    if(not path.parent.exists()):
        path.parent.mkdir(parents = True)
    #We write to a temporary file first, so that a broken download never looks finished
    temporary_path = path.with_name(path.name + ".tmp")
    with requests.get(
        url = url,
        stream = True,
        timeout = TIMEOUT_SECONDS
    ) as response:
        response.raise_for_status()
        with temporary_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size = CHUNK_SIZE):
                file.write(chunk)
    temporary_path.rename(path)
    return path
