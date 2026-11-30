"""Give every Imageable Boston footprint the property assessment of its parcel and the census income of its block group.

The assessment has one row per parcel, and one row per unit in condominium buildings. Condominium buildings leave the
floor area, bedrooms, air conditioning and heating of the building row empty, so we take them from their units.
"""

import geopandas as gpd
import pandas as pd

RESIDENTIAL_LAND_USES = ["R1", "R2", "R3", "R4", "A", "CM"]
CONDOMINIUM_UNIT = "CD"
DWELLINGS_PER_LAND_USE = {"R1": 1, "R2": 2, "R3": 3}
NUMERIC_COLUMNS = ["YR_BUILT", "LIVING_AREA", "BED_RMS", "RES_FLOOR", "RES_UNITS"]
CENTRAL_AIR_CONDITIONING = "C - Central AC"
FORCED_AIR_HEATING = "F - Forced Hot Air"
ELECTRIC_HEATING = ["E - Electric", "P - Heat Pump"]
SUFFOLK_BLOCK_GROUP_PREFIX = "1500000US25025"


def read_assessment(path) -> pd.DataFrame:
    assessment = pd.read_csv(path, dtype=str)
    for column in NUMERIC_COLUMNS:
        assessment[column] = pd.to_numeric(assessment[column].str.replace(",", ""), errors="coerce")
    return assessment


def present_or_missing(condition: pd.Series, field: pd.Series) -> pd.Series:
    return condition.astype(float).where(field.notna())


def features_per_dwelling(rows: pd.DataFrame, dwellings: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "floor_area_per_dwelling": rows["LIVING_AREA"]/dwellings,
        "bedrooms_per_dwelling": rows["BED_RMS"]/dwellings,
        "central_air_conditioning": present_or_missing(rows["AC_TYPE"] == CENTRAL_AIR_CONDITIONING, rows["AC_TYPE"]),
        "forced_air_heating": present_or_missing(rows["HEAT_TYPE"] == FORCED_AIR_HEATING, rows["HEAT_TYPE"]),
        "electric_heating": present_or_missing(rows["HEAT_TYPE"].isin(ELECTRIC_HEATING), rows["HEAT_TYPE"]),
        "renter": (rows["OWN_OCC"] == "N").astype(float),
    }, index=rows.index)


def condominium_features(assessment: pd.DataFrame) -> pd.DataFrame:
    """Average the units of each condominium building. A building is a renter building when most of its units are."""
    units = assessment[assessment["LU"] == CONDOMINIUM_UNIT]
    per_unit = features_per_dwelling(units, dwellings=pd.Series(1, index=units.index))
    per_building = per_unit.groupby(units["CM_ID"]).mean()
    majority_columns = ["central_air_conditioning", "forced_air_heating", "electric_heating", "renter"]
    per_building[majority_columns] = (per_building[majority_columns] >= 0.5).astype(float).where(
        per_building[majority_columns].notna()
    )
    return per_building


def residential_parcels(assessment: pd.DataFrame) -> pd.DataFrame:
    """Return one row per residential parcel, indexed by its GIS_ID, with its features per dwelling."""
    parcels = assessment[assessment["LU"].isin(RESIDENTIAL_LAND_USES)].drop_duplicates("GIS_ID")
    dwellings = parcels["LU"].map(DWELLINGS_PER_LAND_USE).fillna(parcels["RES_UNITS"])
    features = features_per_dwelling(parcels, dwellings)
    condominiums = parcels["LU"] == "CM"
    features.loc[condominiums] = condominium_features(assessment).reindex(parcels.loc[condominiums, "CM_ID"]).to_numpy()
    parcels = pd.concat([parcels[["GIS_ID", "LU", "YR_BUILT", "RES_FLOOR"]], features], axis=1)
    return parcels.assign(dwellings=dwellings).set_index("GIS_ID")


def id_of_polygon_under_each_footprint(footprints: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, id_column: str) -> pd.Series:
    points = footprints[["geometry"]].copy()
    points["geometry"] = footprints.to_crs(polygons.crs).representative_point()
    joined = gpd.sjoin(points, polygons[[id_column, "geometry"]], how="left", predicate="within")
    return joined[~joined.index.duplicated()][id_column]


def read_block_group_income(path) -> pd.Series:
    """Return the median household income of each Suffolk County block group, indexed by its GEOID."""
    table = pd.read_csv(path, sep="|", dtype={"GEO_ID": str})
    table = table[table["GEO_ID"].str.startswith(SUFFOLK_BLOCK_GROUP_PREFIX)]
    income = table["B19013_E001"].where(table["B19013_E001"] >= 0)
    geoid = table["GEO_ID"].str.removeprefix("1500000US")
    return pd.Series(income.to_numpy(), index=geoid.to_numpy(), name="median_household_income")
