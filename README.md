# Hourly building surrogates

Draw homes from ResStock, generate household schedules and predict a year of hourly energy use and indoor temperature. The examples include four pretrained PyTorch models, the national sampler and weather for Chicago and Cambridge, Massachusetts.

Install Git and [uv](https://docs.astral.sh/uv/), then run the first example.

```sh
git clone https://github.com/szvsw/building-timeseries-modeling-examples.git
cd building-timeseries-modeling-examples
uv run --locked python prediction.py
```

The first run installs Python 3.13, fetches the pinned [modeling library](https://github.com/szvsw/building-timeseries-modeling) and its dependencies, unpacks the sampler and compiles schedule generation kernels. Subsequent runs can work offline. The locked environment uses CPU PyTorch on Windows and Linux x86-64. No cloud credentials, simulation software or training data are needed.

## Predict a year

```python
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward.pt")

population = sampler.condition({"County": "IL, Cook County"})
homes = population.sample(4, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)

year = model.predict(buildings, schedules, weather)
print(year.to_frame().head())
print(year.electricity_kw.sum(dim=0).max())  # coincident peak in kW
```

Each row of `year.electricity_kw` is one home. Each column is one hour. Summing across homes first preserves coincidence. The seven quantities include net electricity, natural gas, propane, fuel oil, delivered heating and cooling in kW, and indoor temperature in °C. The models return raw predictions, including occasional small negative values.

## Try a different question

| Script | What to change |
| --- | --- |
| [sampling.py](sampling.py) | Compare a national sample with homes matching known characteristics. |
| [inventory.py](inventory.py) | Edit the partially observed homes in [buildings.csv](data/buildings.csv). Draw a possible version of every home in each trial and calculate the stock peak. |
| [gis.py](gis.py) | [Map each home's contribution](#map-contributions-to-peak-demand) to peak demand using Cambridge footprints and assessor records. Requires `--group gis`. |
| [priors.py](priors.py) | Replace appliance usage probabilities and inspect their effects on refrigerator use. |
| [single_building.py](single_building.py) | Keep all physical facts fixed and try twelve alternative household schedules. |
| [prediction.py](prediction.py) | Change the population, weather or model used for annual prediction. |
| [weather_scenarios.py](weather_scenarios.py) | Compare operating weather, explicit resizing and a 25% cooling capacity increase on the same households. |
| [aggregation.py](aggregation.py) | Compare a coincident peak with the sum of individual peaks. |

Run scripts from this directory with `uv run --locked python <script>.py`. For the GIS example, use the command below. Use `buildings.to_frame()` to inspect prepared inputs and `predictions.to_frame()` for a pandas table.

## Condition on a building inventory

Each row in [buildings.csv](data/buildings.csv) describes one dwelling. The sampler holds filled cells fixed and draws the missing characteristics together in each trial. For home 104, only the county is known. For home 107, the front faces northwest and the finished floor area is 1,000–1,499 ft², so the sampler draws the building type and vintage given those observations and the county.

Use ResStock option labels in the CSV. `Geometry Floor Area` describes the dwelling and `Geometry Stories` counts stories in the entire building. For example, home 109 is a 750–999 ft² apartment in a three-story building. A blank `Neighbors` cell means unknown, while `None` is an observed value.

The inventory can mix counties, PUMAs and missing fields. `stock.sample(trials=256, seed=42)` draws every home once per trial in the original order. To reuse the shared tables across calls, use `stock = sampler.condition(observations).compile()`.

Each prediction uses one weather site. If your inventory spans several sites, group the sampled homes by site before calling `prepare` and `predict` with each site's EPW. The example uses Chicago weather. Preparation rejects homes with a different standard UTC offset.

## Map contributions to peak demand

Which homes draw the most electricity when the group peaks during the first week of July?

```sh
uv run --locked --group gis python gis.py
```

[gis.py](gis.py) reads [92 Cambridge footprints](data/cambridge.geojson), each matched to one detached home. The assessor fields are deliberately incomplete. Home `108-12` has 1,500 ft² of living area and gas heat, so it keeps the `1500-1999` area category and `Natural Gas` in every trial. Its construction year is missing, so its vintage can vary. See the [source and conversion notes](data/cambridge.md) to inspect the draws.

The script predicts all 8,760 hours for eight trials, then selects July 1–7 on the model calendar. Allow a few minutes on CPU. In each trial it sums the 92 homes' electricity demand by hour and finds the hour with the highest total. It reads every home's demand at **that trial's peak hour**. A home's own maximum may occur at another time.

- `outputs/cambridge.png` shows hourly demand and the cumulative distribution of weekly peaks across trials. The bottom row compares annual energy use intensity (EUI) for all 736 dwelling draws with the eight urban EUI values, one per trial.
- `outputs/cambridge.geojson` attaches the mean contribution in kW (`at_peak_kw`) to each original footprint by `building_id`. Summing this field gives the mean of the eight group peaks.

Annual site energy sums electricity, natural gas, propane and fuel oil. Adding delivered heating and cooling would double-count energy. Each dwelling's EUI is its annual site energy divided by its modeled floor area in m² for that draw. For urban EUI, the script sums annual site energy across all 92 homes in a trial and divides by the sum of their floor areas in that same trial.

These are modeled scenarios for a selected group of homes. The example uses one weather year and a small number of draws to illustrate the calculation. It does not estimate measured household loads or the peak of the whole neighborhood.

## Choose a predictor

| File | Network | Size |
| --- | --- | --- |
| [feedforward.pt](models/feedforward.pt) | Feedforward | Full |
| [feedforward-quarter.pt](models/feedforward-quarter.pt) | Feedforward | Quarter |
| [recurrent.pt](models/recurrent.pt) | GRU | Full |
| [recurrent-quarter.pt](models/recurrent-quarter.pt) | GRU | Quarter |

All four use 24 hours of forcing history with separate input encoders and output heads. Start with the full feedforward model for annual work. For a shorter period use, for example, `start="2018-07-01", end="2018-07-08"`. Recurrent models use 24 preceding hours for warmup. A short run can differ substantially from an annual slice. Pass `warmup_hours=None` to advance from January 1.

## Run on an NVIDIA GPU

The default command uses CPU PyTorch. On Windows or Linux x86-64 with a CUDA 13.2 compatible NVIDIA driver, run

```sh
uv run --locked --no-group cpu --group cuda python prediction.py
```

The first GPU run downloads the CUDA build of PyTorch. Each prediction script uses CUDA when PyTorch can access it and falls back to CPU otherwise. Look for `cuda:0` in the output of `prediction.py` to confirm GPU execution. Substitute another script's filename to run it on the same device.

For the Cambridge example, include the GIS dependencies as well.

```sh
uv run --locked --no-group cpu --group cuda --group gis python gis.py
```

Building preparation and schedule generation stay on the CPU. The library chooses the prediction batch size for the model's device. Prediction tensors stay on the GPU until you move them to the CPU or call `to_frame()`.

## What the examples assume

- Weather follows the model's fixed 2018 local-standard calendar. The EPW filename identifies the weather year. Midnight labels the first hour. Only household schedules and controls apply the ResStock daylight-saving convention. Pair your own EPW with homes at the corresponding site.
- The sampler applies the paper's no-EV and no-PV conditions automatically. If a partial heating or cooling outage has no dates, preparation assumes normal availability. Dated outages, year-round outages and absent equipment still apply.
- Both inventories carry no census weights. The Cook County CSV is illustrative. The specified house is a seeded ResStock draw for a detached Cook County home with gas heat and central AC. Its equipment was sized using the 2019 Chicago weather. The two Chicago files illustrate different historical years at one site.

## Research and citation

The four pretrained models accompany the following manuscript.

Samuel Wolk and Christoph Reinhart. *Neural network surrogates for hourly energy use and indoor temperature across the U.S. housing stock under current and future climates.* Preprint forthcoming.

## Sources and licenses

The [MIT license](LICENSE) covers the original example code and all four pretrained model weights in [`models/`](models/). The sampler, GIS data and weather files have separate terms below.

The [library guide](https://github.com/szvsw/building-timeseries-modeling/blob/3d2419c46c4b6142d2fd7cdcfbff7035fe27ab76/docs/hourly-inference.md) describes the inputs, output dimensions and time conventions. The [paper training recipe](https://github.com/szvsw/building-timeseries-modeling/tree/3d2419c46c4b6142d2fd7cdcfbff7035fe27ab76/examples/paper_training) shows how to inspect all 24 architectures and initialize a new model using the normalization parameters from one of the checkpoints here.

The sampler derives from [ResStock 2025 Release 1](https://github.com/NatLabRockies/resstock/tree/dfb702d505b9826ce4f0061073464c42ce9bbc5a). See the [ResStock notice](data/RESSTOCK_LICENSE.md).

The Chicago weather files from the explainable-calibration example adapt [NASA Langley Research Center POWER](https://power.larc.nasa.gov/) Hourly v2.10.5, accessed December 18, 2026, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They combine MERRA-2 and CERES data near O'Hare with corrected EPW calendar and minute fields and dew point capped at dry bulb.

The [Cambridge source notes](data/cambridge.md) credit the City of Cambridge for the building and property records and NASA POWER for the 2019 weather file. They describe the selection, edits and applicable terms.
