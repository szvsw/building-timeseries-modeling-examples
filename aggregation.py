"""Compare coincident and individual electricity peaks over one week."""

from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward-quarter.pt")

population = sampler.condition(
    {
        "County": "IL, Cook County",
        "Electric Vehicle Ownership": "No",
        "Has PV": "No",
    }
)
homes = population.sample(32, seed=42)
buildings = homes.prepare(weather, hvac_outages="ignore_undated")
schedules = buildings.schedules(seed=43)

week = model.predict(buildings, schedules, weather, start="2018-07-01", end="2018-07-08")
demand_kw = week.electricity_kw
total_kw = demand_kw.sum(dim=0)

print("Coincident peak (kW)", total_kw.max().item())
print("Peak hour starting at", week.time[int(total_kw.argmax())])
print("Sum of individual peaks (kW)", demand_kw.amax(dim=1).sum().item())
