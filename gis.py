"""Compare annual energy use and contributions to the July 1–7 peak in Cambridge."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import torch
from building_timeseries_modeling import Sampler, Surrogate, Weather
from building_timeseries_modeling.resstock.rows import decode_rows

# Each footprint in this sample represents one detached home.
footprints = gpd.read_file("data/cambridge.geojson").set_index("building_id", verify_integrity=True)
# Catch invalid values before binning could turn them into missing observations.
for field, invalid in {
    "living_area_ft2": footprints.living_area_ft2 <= 0,
    "stories": footprints.stories <= 0,
    "year_built": (footprints.year_built < 1) | (footprints.year_built > 2019),
}.items():
    if invalid.any():
        raise ValueError(f"Invalid {field} by building_id\n{footprints.loc[invalid, field]}")

observations = pd.DataFrame(index=footprints.index)
observations["County"] = "MA, Middlesex County"
observations["Geometry Building Type RECS"] = footprints.property_class.replace(
    {"SNGL-FAM-RES": "Single-Family Detached"}
)
observations["Heating Fuel"] = footprints.heat_fuel.replace(
    {"Gas": "Natural Gas", "Oil": "Fuel Oil", "Combination": None}
)

# Keep missing values unknown. Fractional assessor stories have no direct ResStock match.
stories = footprints.stories
observations["Geometry Stories"] = stories.where(stories % 1 == 0).astype("Int64").astype("string")
observations["Geometry Floor Area"] = pd.cut(
    footprints.living_area_ft2,
    bins=[0, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, float("inf")],
    labels=[
        "0-499",
        "500-749",
        "750-999",
        "1000-1499",
        "1500-1999",
        "2000-2499",
        "2500-2999",
        "3000-3999",
        "4000+",
    ],
    right=False,
)
observations["Vintage"] = pd.cut(
    footprints.year_built,
    bins=[1, *range(1940, 2021, 10)],
    labels=["<1940", *[f"{year}s" for year in range(1940, 2020, 10)]],
    right=False,
)
print("Homes with evidence for each characteristic", observations.count(), sep="\n")

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/cambridge-2019.epw")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Surrogate.load("models/feedforward.pt", device=device)

homes = sampler.condition(observations).sample(trials=8, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)
print("Predicting a full year on", device)
year = model.predict(buildings, schedules, weather)

# Select July 1–7 from the full model year. Shape is [trial, home, hour].
week = year.time.slice_indexer("2018-07-01", "2018-07-07")
hours = pd.DatetimeIndex(year.time[week])
demand_kw = year.electricity_kw[..., week].cpu()
total_kw = demand_kw.sum(dim=1)
peak_kw, peak_hour = total_kw.max(dim=1)
peaks = pd.DataFrame({"hour": hours[peak_hour.numpy()], "peak_kw": peak_kw.numpy()})
print(peaks.rename_axis("trial").to_string(float_format="{:.1f}".format))

# Read every home at the same hour within each trial, then average over trials.
at_peak = demand_kw[torch.arange(len(peaks)), :, peak_hour]
contribution = pd.Series(at_peak.mean(dim=0).numpy(), index=year.building_ids, name="at_peak_kw")
print("Largest mean contributions (kW)", contribution.nlargest(5).round(2), sep="\n")
mapped = footprints.join(contribution, validate="one_to_one")

output = Path("outputs")
output.mkdir(exist_ok=True)
mapped.to_file(output / "cambridge.geojson", index=True)

# Each prediction covers one hour. Sum site electricity and fuels once per home and trial.
annual_kwh = (
    year.electricity_kw.sum(dim=-1)
    + year.natural_gas_kw.sum(dim=-1)
    + year.propane_kw.sum(dim=-1)
    + year.fuel_oil_kw.sum(dim=-1)
).cpu()
area_ft2 = decode_rows(buildings.frame)["floor_area_ft2"]
area_m2 = area_ft2.reshape_as(annual_kwh) * 0.09290304

# Keep every dwelling draw. For urban EUI, sum over homes within each trial first.
dwelling_eui = annual_kwh / area_m2
urban_eui = annual_kwh.sum(dim=1) / area_m2.sum(dim=1)

fig, ((chart, peaks_cdf), (homes_hist, urban_cdf)) = plt.subplots(
    2, 2, figsize=(12, 8), layout="constrained"
)
chart.plot(hours, total_kw.T.numpy(), color="#11756f", alpha=0.5, linewidth=1)
chart.scatter(
    peaks.hour, peaks.peak_kw, color="#c24720", s=22, label="Peak in each trial", zorder=3
)
chart.set_xticks(hours[::24], hours.strftime("%b %d")[::24])
chart.set(
    title=f"Hourly demand of {len(mapped)} Cambridge homes",
    ylabel="Electricity (kW)",
    xlabel="Local standard time",
    ylim=(0, None),
)
chart.legend(frameon=False)

median = dwelling_eui.quantile(0.5).item()
homes_hist.hist(dwelling_eui.flatten().numpy(), bins=25, color="#11756f", edgecolor="white")
homes_hist.axvline(median, color="#c24720", linestyle="--", label=f"Median {median:.1f} kWh/m²")
homes_hist.set(
    title="Annual EUI of individual dwellings",
    xlabel="Dwelling site energy per floor area (kWh/m²)",
    ylabel="Number of draws",
)
homes_hist.legend(frameon=False)

# Both right-hand panels have one point per trial.
for ax, values, title, label in [
    (peaks_cdf, peak_kw, "Distribution of weekly peaks", "Peak demand of all homes combined (kW)"),
    (urban_cdf, urban_eui, "Annual urban EUI", "Total site energy / total floor area (kWh/m²)"),
]:
    ordered = values.sort().values.numpy()
    share = [i / len(ordered) for i in range(1, len(ordered) + 1)]
    ax.ecdf(ordered, color="#11756f", linewidth=2)
    ax.scatter(ordered, share, color="#c24720", s=28, zorder=3, clip_on=False)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(title=title, xlabel=label, ylabel="Share of trials at or below this value")

for ax in fig.axes:
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)

fig.savefig(output / "cambridge.png", dpi=160)
print("Saved", output / "cambridge.geojson", "and", output / "cambridge.png")
