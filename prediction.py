"""Predict a full year of hourly energy use and indoor temperature."""

import torch
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Surrogate.load("models/feedforward.pt", device=device)

population = sampler.condition({"County": "IL, Cook County", "Heating Fuel": "Natural Gas"})

homes = population.sample(4, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)
year = model.predict(buildings, schedules, weather)

print("Prediction device", year.electricity_kw.device)
print(year.to_frame().head())
print("Annual electricity per home (kWh)", year.electricity_kw.sum(dim=-1))
print("Highest indoor temperature per home (°C)", year.indoor_temperature_c.amax(dim=-1))
