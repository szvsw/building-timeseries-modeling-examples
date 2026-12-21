"""Compare two weather years with fixed, resized and enlarged cooling systems."""

from building_timeseries_modeling import Sampler, Surrogate, Weather

reference = Weather.from_epw("weather/chicago-2019.epw")
other = Weather.from_epw("weather/chicago-2017.epw")
model = Surrogate.load("models/recurrent-quarter.pt")

sampler = Sampler.load("data/resstock.pt.gz")
population = sampler.condition(
    {
        "County": "IL, Cook County",
        "HVAC Cooling Type": "Central AC",
        "Electric Vehicle Ownership": "No",
        "Has PV": "No",
    }
)
homes = population.sample(4, seed=42)
installed = homes.prepare(reference, hvac_outages="ignore_undated")
schedules = installed.schedules(seed=43)

resized = installed.resize_hvac(weather=other)
enlarged = installed.with_capacities(cooling_kw=1.25 * installed.cooling_capacity_kw)

for name, buildings, weather in [
    ("Reference", installed, reference),
    ("Different weather", installed, other),
    ("Resized for different weather", resized, other),
    ("25% more cooling capacity", enlarged, other),
]:
    week = model.predict(buildings, schedules, weather, start="2018-07-01", end="2018-07-08")
    print(name)
    print("Installed cooling (kW thermal)", buildings.cooling_capacity_kw)
    print("Maximum indoor temperatures (°C)", week.indoor_temperature_c.amax(dim=-1))
