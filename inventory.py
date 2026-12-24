"""Predict a July week for several possible versions of the same homes."""

import pandas as pd
import torch
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Surrogate.load("models/feedforward.pt", device=device)

# Read options such as "2" and "None" as labels. Only blank cells are unknown.
observations = pd.read_csv(
    "data/buildings.csv", index_col="building_id", dtype=str, keep_default_na=False, na_values=[""]
)
stock = sampler.condition(observations)
homes = stock.sample(trials=10, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)

week = model.predict(buildings, schedules, weather, start="2018-07-01", end="2018-07-08")
print(week.dims, week.building_ids)
print(week.to_frame().head())

# Sum over homes within each trial, then take the largest hourly demand.
demand_kw = week.electricity_kw.sum(dim=1)
peaks_kw = demand_kw.amax(dim=-1)
print("Coincident peak in each trial (kW)", peaks_kw)
print("Median peak (kW)", peaks_kw.quantile(0.5).item())
