"""Compare a national draw with a sample of Chicago-area gas-heated homes."""

from building_timeseries_modeling import Sampler

sampler = Sampler.load("data/resstock.pt.gz")
national = sampler.sample(1000, seed=42)

local = sampler.condition({"County": "IL, Cook County", "Heating Fuel": "Natural Gas"})
homes = local.sample(1000, seed=42)

print("National vintage shares")
print(national.to_frame()["in.vintage"].value_counts(normalize=True))
print("Cook County vintage shares among gas-heated homes")
print(homes.to_frame()["in.vintage"].value_counts(normalize=True))
