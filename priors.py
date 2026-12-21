"""Change the stock's appliance usage distribution before drawing homes."""

from building_timeseries_modeling import Categorical, Sampler

sampler = Sampler.load("data/resstock.pt.gz")
alternative = sampler.with_priors(
    {
        "Usage Level": Categorical({"Medium": 0.60, "High": 0.40}),
    }
)

evidence = {"County": "IL, Cook County", "Vintage": "1980s"}
homes = alternative.condition(evidence).sample(1000, seed=42)
facts = homes.to_frame()

print(facts["in.usage_level"].value_counts(normalize=True))
print(facts[["in.usage_level", "in.refrigerator_usage_level"]].head(10))
