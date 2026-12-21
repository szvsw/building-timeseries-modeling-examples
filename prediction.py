"""Predict a full year of hourly energy use and indoor temperature."""

from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward.pt")

population = sampler.condition(
    {
        "County": "IL, Cook County",
        "Heating Fuel": "Natural Gas",
        "Electric Vehicle Ownership": "No",
        "Has PV": "No",
    }
)

homes = population.sample(4, seed=42)
buildings = homes.prepare(weather, hvac_outages="ignore_undated")
schedules = buildings.schedules(seed=43)
year = model.predict(buildings, schedules, weather)

print(year.to_frame().head())
print("Annual electricity per home (kWh)", year.electricity_kw.sum(dim=-1))
print("Highest indoor temperature per home (°C)", year.indoor_temperature_c.amax(dim=-1))
