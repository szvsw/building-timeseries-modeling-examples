"""Hold the building fixed and vary household schedules."""

import pandas as pd
import torch
from building_timeseries_modeling import Buildings, Surrogate, Weather

weather = Weather.from_epw("weather/chicago-2019.epw")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Surrogate.load("models/recurrent.pt", device=device)
facts = pd.read_parquet("data/house.parquet")
house = Buildings.from_frame(facts, weather=weather)

schedules = house.schedules(realizations=12, seed=43)
week = model.predict(house, schedules, weather, start="2018-07-01", end="2018-07-08")

# These schedules represent alternatives for one house.
print(week.dims)
print("Weekly electricity by schedule (kWh)", week.electricity_kw.sum(dim=-1))
peak_c = week.indoor_temperature_c.amax(dim=-1)
print("Median of the 12 maximum indoor temperatures (°C)", peak_c.quantile(0.5).item())
