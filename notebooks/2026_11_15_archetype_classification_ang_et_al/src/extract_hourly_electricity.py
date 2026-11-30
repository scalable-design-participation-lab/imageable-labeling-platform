"""Download the 2018 load profiles of the ResStock dwelling units of Boston and sum them to hourly electricity use.

ResStock (NREL, 2025 release 1, actual 2018 weather) simulates one dwelling unit per file, in 15-minute steps that
end at the time stamp. We keep the total electricity of every unit and write one table with one row per unit and hour.

    python extract_hourly_electricity.py <output parquet>
"""

import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RESSTOCK_URL = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock"
    "/2025/resstock_amy2018_release_1"
)
METADATA_URL = f"{RESSTOCK_URL}/metadata_and_annual_results/by_state/full/parquet/state=MA/MA_upgrade0.parquet"
TIMESERIES_URL = f"{RESSTOCK_URL}/timeseries_individual_buildings/by_state/upgrade=0/state=MA/{{bldg_id}}-0.parquet"
ELECTRICITY_COLUMN = "out.electricity.total.energy_consumption..kwh"
BOSTON_PUMAS = ["G25003301", "G25003302", "G25003303", "G25003304", "G25003305"]
STEP_LENGTH = pd.Timedelta(minutes=15)
PARALLEL_DOWNLOADS = 8
ATTEMPTS = 3


def read_parquet_from_url(url: str, columns: list[str]) -> pd.DataFrame:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return pd.read_parquet(io.BytesIO(response.read()), columns=columns)
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(10*attempt)


def boston_dwelling_units() -> list[int]:
    metadata = read_parquet_from_url(METADATA_URL, columns=["bldg_id", "in.puma"])
    return metadata.loc[metadata["in.puma"].isin(BOSTON_PUMAS), "bldg_id"].tolist()


def hourly_electricity(bldg_id: int) -> pd.DataFrame:
    steps = read_parquet_from_url(TIMESERIES_URL.format(bldg_id=bldg_id), columns=["timestamp", ELECTRICITY_COLUMN])
    hour_of_step = (steps["timestamp"] - STEP_LENGTH).dt.floor("h")
    hourly = steps.groupby(hour_of_step)[ELECTRICITY_COLUMN].sum()
    return pd.DataFrame({"bldg_id": bldg_id, "hour": hourly.index, "electricity_kwh": hourly.to_numpy()})


def write_atomically(table: pd.DataFrame, output_path: Path) -> None:
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    table.to_parquet(temporary_path, index=False)
    temporary_path.rename(output_path)


def main(output_path: Path) -> None:
    if output_path.exists():
        return
    bldg_ids = boston_dwelling_units()
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        tables = list(pool.map(hourly_electricity, bldg_ids))
    write_atomically(pd.concat(tables, ignore_index=True), output_path)
    print(f"{len(bldg_ids)} dwelling units, {sum(len(t) for t in tables)} hourly rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
