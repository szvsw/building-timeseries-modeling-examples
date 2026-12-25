# Hourly building surrogates

Draw homes from ResStock, generate household schedules and predict a year of hourly energy use and indoor temperature. The example includes four pretrained PyTorch models, the national sampler and two Chicago weather files.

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
| [priors.py](priors.py) | Replace appliance usage probabilities and inspect their effects on refrigerator use. |
| [single_building.py](single_building.py) | Keep all physical facts fixed and try twelve alternative household schedules. |
| [prediction.py](prediction.py) | Change the population, weather or model used for annual prediction. |
| [weather_scenarios.py](weather_scenarios.py) | Compare operating weather, explicit resizing and a 25% cooling capacity increase on the same households. |
| [aggregation.py](aggregation.py) | Compare a coincident peak with the sum of individual peaks. |

Run any script from this directory with `uv run --locked python <script>.py`. Use `buildings.to_frame()` to inspect prepared inputs and `predictions.to_frame()` for a pandas table.

## Condition on a building inventory

Each row in [buildings.csv](data/buildings.csv) describes one dwelling. The sampler holds filled cells fixed and draws the missing characteristics together in each trial. For home 104, only the county is known. For home 107, the front faces northwest and the finished floor area is 1,000–1,499 ft², so the sampler draws the building type and vintage given those observations and the county.

Use ResStock option labels in the CSV. `Geometry Floor Area` describes the dwelling and `Geometry Stories` counts stories in the entire building. For example, home 109 is a 750–999 ft² apartment in a three-story building. A blank `Neighbors` cell means unknown, while `None` is an observed value.

The inventory can mix counties, PUMAs and missing fields. `stock.sample(trials=256, seed=42)` draws every home once per trial in the original order. To reuse the shared tables across calls, use `stock = sampler.condition(observations).compile()`.

Each prediction uses one weather site. If your inventory spans several sites, group the sampled homes by site before calling `prepare` and `predict` with each site's EPW. The example uses Chicago weather. Preparation rejects homes with a different standard UTC offset.

## Choose a predictor

These four files match the epoch-300 predictors in the `hourly-models-v1` collection. They are bundled here so you can run the examples without downloading the collection. Use the model IDs below to match each file to its entry in the 24-model comparison.

| File | Model ID | Network | Size |
| --- | --- | --- | --- |
| [feedforward.pt](models/feedforward.pt) | `FF-EH-24-L` | Feedforward | Full |
| [feedforward-quarter.pt](models/feedforward-quarter.pt) | `FF-EH-24-S` | Feedforward | Quarter |
| [recurrent.pt](models/recurrent.pt) | `GRU-EH-24-L` | GRU | Full |
| [recurrent-quarter.pt](models/recurrent-quarter.pt) | `GRU-EH-24-S` | GRU | Quarter |

All four use 24 hours of forcing history with separate input encoders and output heads. Start with the full feedforward model for annual work. For a shorter period use, for example, `start="2018-07-01", end="2018-07-08"`. Recurrent models use 24 preceding hours for warmup. A short run can differ substantially from an annual slice. Pass `warmup_hours=None` to advance from January 1.

For the national full-year comparison, the main GRU runs reset recurrent state every 25 hours. The full-size GRU also runs continuously and with 101-hour resets. The warmup option in these examples controls the history before a request and does not schedule periodic resets.

## Run on an NVIDIA GPU

The default command uses CPU PyTorch. On Windows or Linux x86-64 with a CUDA 13.2 compatible NVIDIA driver, run

```sh
uv run --locked --no-group cpu --group cuda python prediction.py
```

The first GPU run downloads the CUDA build of PyTorch. The script prints the prediction device. Look for `cuda:0` to confirm GPU execution. If PyTorch cannot access a GPU, this script falls back to `cpu`.

To use the GPU in another prediction script, add `device="cuda"` to its `Surrogate.load(...)` call and use the same command with that script's filename. Building preparation and schedule generation stay on the CPU. Prediction tensors stay on the GPU until you move them to the CPU or call `to_frame()`.

## What the examples assume

- Weather follows the model's fixed 2018 local-standard calendar. The EPW filename identifies the weather year. Midnight labels the first hour. Only household schedules and controls apply the ResStock daylight-saving convention. Pair your own EPW with homes at the corresponding site.
- The sampler applies the paper's no-EV and no-PV conditions automatically. If a partial heating or cooling outage has no dates, preparation assumes normal availability. Dated outages, year-round outages and absent equipment still apply.
- The inventory records are illustrative and carry no census weights. The specified house is a seeded ResStock draw for a detached Cook County home with gas heat and central AC. Its equipment was sized using the 2019 weather. The two weather files illustrate different historical years at one site.

## Research and citation

The four pretrained models accompany the following manuscript.

Samuel Wolk and Christoph Reinhart. *Neural network surrogates for hourly energy use and indoor temperature across the U.S. housing stock under current and future climates.* Preprint forthcoming.

## Sources and licenses

The [MIT license](LICENSE) covers the original example code and all four pretrained model weights in [`models/`](models/). The sampler and weather files have separate terms below.

The [library guide](https://github.com/szvsw/building-timeseries-modeling/blob/2c1233641ebf34e95f3fda9f39eb0b5963d453ec/docs/hourly-inference.md) describes the inputs, output dimensions and time conventions. The [paper training recipe](https://github.com/szvsw/building-timeseries-modeling/tree/2c1233641ebf34e95f3fda9f39eb0b5963d453ec/examples/paper_training) shows how to inspect all 24 architectures and initialize a new model using the normalization parameters from one of the checkpoints here.

The sampler derives from [ResStock 2025 Release 1](https://github.com/NatLabRockies/resstock/tree/dfb702d505b9826ce4f0061073464c42ce9bbc5a). See the [ResStock notice](data/RESSTOCK_LICENSE.md).

Weather files from the explainable-calibration example adapt [NASA Langley Research Center POWER](https://power.larc.nasa.gov/) Hourly v2.10.5, accessed December 18, 2026, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They combine MERRA-2 and CERES data near O'Hare with corrected EPW calendar and minute fields and dew point capped at dry bulb.
