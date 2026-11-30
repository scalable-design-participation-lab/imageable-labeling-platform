"""Download public files once into data/, so that the notebooks always read the same copy."""

from pathlib import Path

import requests

CHUNK_SIZE = 1_000_000


def download_if_missing(url: str, path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        with temporary_path.open("wb") as file:
            for chunk in response.iter_content(CHUNK_SIZE):
                file.write(chunk)
    temporary_path.rename(path)
    return path
