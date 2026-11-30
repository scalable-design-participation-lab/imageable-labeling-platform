"""Read the Property Assessment table of the City of Boston, and keep the houses of one, two and three families.

The table is at https://data.boston.gov/dataset/property-assessment. Its attribute BLDG_TYPE is the style of each house.
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd

NUMERIC_COLUMNS = ["YR_BUILT", "LIVING_AREA", "BED_RMS", "TT_RMS", "FULL_BTH", "KITCHENS", "RES_FLOOR"]
#The land use code of a house gives its number of dwellings
DWELLINGS_PER_HOUSE_LAND_USE = {"R1": 1, "R2": 2, "R3": 3}
HOUSE_COLUMNS = ["GIS_ID", "LU", "BLDG_TYPE", "YR_BUILT", "RES_FLOOR", "BED_RMS", "TT_RMS", "FULL_BTH", "KITCHENS", "LIVING_AREA"]


def read_assessment(path: Path)-> pd.DataFrame:
    assessment = pd.read_csv(
        filepath_or_buffer = path,
        dtype = str
    )
    n_columns = len(NUMERIC_COLUMNS)
    for i in range(0, n_columns):
        column = NUMERIC_COLUMNS[i]
        assessment[column] = pd.to_numeric(
            assessment[column].str.replace(pat = ",", repl = ""),
            errors = "coerce"
        )
    return assessment


def get_style(building_type: pd.Series)-> pd.Series:
    #"CL - Colonial" becomes "Colonial", and "TF - Two Fam Stack" becomes "Two Fam Stack"
    return building_type.str.split(" - ").str[-1]


def get_houses(assessment: pd.DataFrame)-> pd.DataFrame:
    """Return one row per house of one, two or three families, indexed by GIS_ID, with its style and its rooms per dwelling."""
    house_rows = assessment[assessment["LU"].isin(list(DWELLINGS_PER_HOUSE_LAND_USE))]
    houses = house_rows.drop_duplicates(subset = "GIS_ID")[HOUSE_COLUMNS].copy()
    houses["style"] = get_style(houses["BLDG_TYPE"])
    houses["dwellings"] = houses["LU"].map(DWELLINGS_PER_HOUSE_LAND_USE)
    houses["bedrooms_per_dwelling"] = houses["BED_RMS"]/houses["dwellings"]
    houses["rooms_per_dwelling"] = houses["TT_RMS"]/houses["dwellings"]
    houses["full_bathrooms_per_dwelling"] = houses["FULL_BTH"]/houses["dwellings"]
    houses["living_area_per_dwelling"] = houses["LIVING_AREA"]/houses["dwellings"]
    return houses.set_index("GIS_ID")


def get_id_of_polygon_under_each_footprint(
    footprints: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    id_column: str
    )-> pd.Series:
    """Return, for each footprint, the id of the polygon that holds a point inside the footprint."""
    points = gpd.GeoDataFrame(geometry = footprints.to_crs(polygons.crs).representative_point())
    joined = gpd.sjoin(
        left_df = points,
        right_df = polygons[[id_column, "geometry"]],
        how = "left",
        predicate = "within"
    )
    #A point on the border of two polygons joins both, and we keep the first one
    return joined[~joined.index.duplicated()][id_column]
