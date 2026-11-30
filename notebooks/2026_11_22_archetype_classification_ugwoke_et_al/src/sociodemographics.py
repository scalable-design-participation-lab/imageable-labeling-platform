"""Download the income, age, race and education of the Suffolk County block groups from the ACS, with censusdis."""

import censusdis.data as ced
import pandas as pd
from censusdis.datasets import ACS5

ACS_YEAR = 2022
MASSACHUSETTS = "25"
SUFFOLK_COUNTY = "025"
ACS_VARIABLES = {
    "B19013_001E": "median household income",
    "B01002_001E": "median age",
    "B03002_001E": "total population",
    "B03002_003E": "White alone, not Hispanic or Latino",
    "B03002_004E": "Black alone, not Hispanic or Latino",
    "B03002_006E": "Asian alone, not Hispanic or Latino",
    "B03002_012E": "Hispanic or Latino",
    "B15003_001E": "population 25 years and over",
    "B15003_022E": "bachelor's degree",
    "B15003_023E": "master's degree",
    "B15003_024E": "professional school degree",
    "B15003_025E": "doctorate degree",
}


def download_block_group_variables(api_key: str | None)-> pd.DataFrame:
    table = ced.download(
        dataset = ACS5,
        vintage = ACS_YEAR,
        download_variables = list(ACS_VARIABLES),
        state = MASSACHUSETTS,
        county = SUFFOLK_COUNTY,
        block_group = "*",
        api_key = api_key
    )
    table["GEOID"] = table["STATE"] + table["COUNTY"] + table["TRACT"] + table["BLOCK_GROUP"]
    return table.set_index("GEOID")


def get_sociodemographic_characteristics(table: pd.DataFrame)-> pd.DataFrame:
    """Turn the counts of the ACS into the median income, the median age, and percentages of the population."""
    population = table["B03002_001E"]
    adults = table["B15003_001E"]
    bachelor_or_more = table["B15003_022E"] + table["B15003_023E"] + table["B15003_024E"] + table["B15003_025E"]
    return pd.DataFrame(
        data = {
            "median_household_income": table["B19013_001E"],
            "median_age": table["B01002_001E"],
            "white_percent": 100*table["B03002_003E"]/population,
            "black_percent": 100*table["B03002_004E"]/population,
            "asian_percent": 100*table["B03002_006E"]/population,
            "hispanic_or_latino_percent": 100*table["B03002_012E"]/population,
            "bachelor_or_more_percent": 100*bachelor_or_more/adults,
        },
        index = table.index
    )
