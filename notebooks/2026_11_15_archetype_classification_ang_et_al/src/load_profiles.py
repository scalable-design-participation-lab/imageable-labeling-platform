"""Build the 96-hour load profiles that Ang, Berzolla and Reinhart cluster.

They kept the hourly electricity of the two consecutive coldest days and of the two consecutive hottest days of the
year, a Friday and a Saturday each time, so that a profile shows a weekday and a weekend day in winter and in summer.
"""

import pandas as pd

HOURS_PER_DAY = 24
FRIDAY = 4
TEMPERATURE_COLUMN = "Dry Bulb Temperature [°C]"


def daily_mean_temperature(weather: pd.DataFrame) -> pd.Series:
    hour_start = pd.to_datetime(weather["date_time"]) - pd.Timedelta(hours=1)
    return weather[TEMPERATURE_COLUMN].groupby(hour_start.dt.normalize().to_numpy()).mean()


def friday_and_saturday_temperatures(daily_temperature: pd.Series) -> pd.Series:
    """Return the mean temperature of every Friday and the Saturday after it, indexed by the Friday."""
    mean_with_next_day = daily_temperature.rolling(2).mean().shift(-1)
    fridays = daily_temperature.index[daily_temperature.index.dayofweek == FRIDAY]
    return mean_with_next_day.loc[fridays].dropna()


def coldest_and_hottest_fridays_and_saturdays(weather: pd.DataFrame) -> list[pd.Timestamp]:
    two_day_temperatures = friday_and_saturday_temperatures(daily_mean_temperature(weather))
    coldest_friday = two_day_temperatures.idxmin()
    hottest_friday = two_day_temperatures.idxmax()
    next_day = pd.Timedelta(days=1)
    return [coldest_friday, coldest_friday + next_day, hottest_friday, hottest_friday + next_day]


def hourly_profiles(hourly_electricity: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    """Return one row per dwelling unit with the hourly electricity of the days, in the order of the days."""
    day = hourly_electricity["hour"].dt.normalize()
    selected = hourly_electricity[day.isin(days)]
    position_of_day = {d: i for i, d in enumerate(days)}
    hour_of_profile = day[selected.index].map(position_of_day)*HOURS_PER_DAY + selected["hour"].dt.hour
    return selected.assign(hour_of_profile=hour_of_profile).pivot(
        index="bldg_id", columns="hour_of_profile", values="electricity_kwh"
    )


def remove_baseload(profiles: pd.DataFrame) -> pd.DataFrame:
    """Subtract from every hour the lowest hour of its day, which the paper calls baseload de-minimization."""
    number_of_days = profiles.shape[1]//HOURS_PER_DAY
    days = [profiles.iloc[:, d*HOURS_PER_DAY:(d + 1)*HOURS_PER_DAY] for d in range(number_of_days)]
    return pd.concat([day.sub(day.min(axis=1), axis=0) for day in days], axis=1)


def scale_from_zero_to_one(profiles: pd.DataFrame) -> pd.DataFrame:
    lowest = profiles.min(axis=1)
    highest = profiles.max(axis=1)
    return profiles.sub(lowest, axis=0).div(highest - lowest, axis=0)
