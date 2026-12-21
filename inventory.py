"""Predict a July week for several possible versions of the same four homes."""

import pandas as pd
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward.pt")

# Blank cells are unknown. The ResStock option "None" is a real label.
observations = pd.read_csv(
    "data/buildings.csv", index_col="building_id", keep_default_na=False, na_values=[""]
)
stock = sampler.condition(observations)
homes = stock.sample(trials=10, seed=42)
buildings = homes.prepare(weather, hvac_outages="ignore_undated")
schedules = buildings.schedules(seed=43)

week = model.predict(buildings, schedules, weather, start="2018-07-01", end="2018-07-08")
print(week.dims, week.building_ids)
print(week.to_frame().head())

# Sum over homes within each trial, then take the largest hourly demand.
demand_kw = week.electricity_kw.sum(dim=1)
peaks_kw = demand_kw.amax(dim=-1)
print("Coincident peak in each trial (kW)", peaks_kw)
print("Median peak (kW)", peaks_kw.quantile(0.5).item())
