"""Describe the ResStock dwelling units and the Boston buildings with the same features.

The classifier learns the energy clusters from the ResStock units, and then it labels the Boston buildings. That only
works if both carry the same features with the same meaning, so this module turns each source into the same table.
"""

import pandas as pd

REFERENCE_YEAR = 2018
BUILDING_TYPES = ["single_family", "two_to_four_dwellings", "five_or_more_dwellings"]
FEATURES = [
    "building_age",
    *BUILDING_TYPES,
    "floor_area_per_dwelling",
    "stories",
    "bedrooms_per_dwelling",
    "central_air_conditioning",
    "forced_air_heating",
    "electric_heating",
    "household_income",
    "renter",
]

VINTAGE_YEAR = {
    "<1940": 1930,
    "1940s": 1945,
    "1950s": 1955,
    "1960s": 1965,
    "1970s": 1975,
    "1980s": 1985,
    "1990s": 1995,
    "2000s": 2005,
    "2010s": 2015,
}
RESSTOCK_BUILDING_TYPE = {
    "Single-Family Detached": "single_family",
    "Single-Family Attached": "single_family",
    "Multi-Family with 2 - 4 Units": "two_to_four_dwellings",
    "Multi-Family with 5+ Units": "five_or_more_dwellings",
}
RESSTOCK_CENTRAL_COOLING = ["Central AC", "Ducted Heat Pump"]
RESSTOCK_FORCED_AIR_HEATING = ["Ducted Heating", "Ducted Heat Pump"]

BOSTON_BUILDING_TYPE = {
    "R1": "single_family",
    "R2": "two_to_four_dwellings",
    "R3": "two_to_four_dwellings",
    "R4": "five_or_more_dwellings",
    "A": "five_or_more_dwellings",
}


def one_column_per_building_type(building_type: pd.Series) -> dict[str, pd.Series]:
    return {name: (building_type == name).astype(int) for name in BUILDING_TYPES}


def resstock_features(units: pd.DataFrame) -> pd.DataFrame:
    building_type = units["in.geometry_building_type_recs"].map(RESSTOCK_BUILDING_TYPE)
    features = pd.DataFrame({
        "building_age": REFERENCE_YEAR - units["in.vintage"].map(VINTAGE_YEAR),
        **one_column_per_building_type(building_type),
        "floor_area_per_dwelling": units["in.sqft..ft2"],
        "stories": units["in.geometry_stories"].astype(float),
        "bedrooms_per_dwelling": units["in.bedrooms"].astype(float),
        "central_air_conditioning": units["in.hvac_cooling_type"].isin(RESSTOCK_CENTRAL_COOLING).astype(int),
        "forced_air_heating": units["in.hvac_heating_type"].isin(RESSTOCK_FORCED_AIR_HEATING).astype(int),
        "electric_heating": (units["in.heating_fuel"] == "Electricity").astype(int),
        "household_income": units["in.representative_income"].astype(float),
        "renter": (units["in.tenure"] == "Renter").astype(int),
    })
    return features.set_index(units["bldg_id"])[FEATURES]


def boston_building_type(buildings: pd.DataFrame) -> pd.Series:
    by_land_use = buildings["LU"].map(BOSTON_BUILDING_TYPE)
    by_condominium_units = pd.cut(
        buildings["dwellings"], bins=[0, 1, 4, float("inf")], labels=BUILDING_TYPES
    ).astype(object)
    return by_land_use.where(buildings["LU"] != "CM", by_condominium_units)


def boston_features(buildings: pd.DataFrame) -> pd.DataFrame:
    """Return the features of the Boston buildings. A missing value stays missing, for the imputation of the paper."""
    features = pd.DataFrame({
        "building_age": REFERENCE_YEAR - buildings["YR_BUILT"],
        **one_column_per_building_type(boston_building_type(buildings)),
        "floor_area_per_dwelling": buildings["floor_area_per_dwelling"],
        "stories": buildings["RES_FLOOR"],
        "bedrooms_per_dwelling": buildings["bedrooms_per_dwelling"],
        "central_air_conditioning": buildings["central_air_conditioning"],
        "forced_air_heating": buildings["forced_air_heating"],
        "electric_heating": buildings["electric_heating"],
        "household_income": buildings["median_household_income"],
        "renter": buildings["renter"],
    }, index=buildings.index)
    return features[FEATURES]
