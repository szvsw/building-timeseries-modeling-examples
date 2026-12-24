# Cambridge example inputs

Each [footprint](cambridge.geojson) represents one detached home in Cambridge, Massachusetts. The 92 homes form a teaching sample from census tract `25017354300`. The building IDs and visible assessor values come from City records. We deliberately hid some values to show how [gis.py](../gis.py) handles different levels of evidence within one inventory.

## From assessor fields to observations

| GeoJSON field | Source field | How the example uses it |
| --- | --- | --- |
| `building_id` | `BLDGID` | Identifies each footprint throughout sampling, prediction and the final join. |
| `property_class` | `PropertyClass` | Maps `SNGL-FAM-RES` to `Single-Family Detached` for these screened homes. The class alone does not establish detachment. |
| `living_area_ft2` | `Interior_LivingArea` | Uses finished living area as a proxy for ResStock dwelling floor area. An area of 1,500 ft² starts the `1500-1999` category. The model uses a representative area for the type and category. |
| `stories` | `Exterior_NumStories` | Retains whole numbers as option labels. Leaves fractional values such as 1.75 unknown. |
| `year_built` | `Condition_YearBuilt` | Groups years before 1940 together and subsequent years by decade through the 2010s. |
| `heat_fuel` | `Systems_HeatFuel` | Assumes `Gas` means natural gas and `Oil` means fuel oil. Leaves `Combination` unknown. |

All rows share Middlesex County. A missing area stays unknown. Multiplying footprint area by story count would place 39 of the 45 homes with whole story counts in a different area category, based on the records before masking. The footprint also leaves the front facade and shading context ambiguous. We let the sampler draw orientation and neighbors.

For every four records sorted by building ID as text, we hid area, stories, year and fuel in the first, year in the second, and fuel in the third. The fourth retains all source fields in the table. After conversion, 69 homes have an area category, 46 have a vintage, 45 have a heating fuel and 33 have a whole story count. This pattern illustrates missing evidence and says nothing about completeness of the City's records.

## Inspect one home across trials

In [gis.py](../gis.py), insert these lines just after `homes = sampler.condition(...).sample(...)`.

```python
draws = homes.to_frame().xs("108-12", level="building")
print(draws[["in.geometry_floor_area", "in.heating_fuel", "in.vintage"]])
```

Each row is one trial. The area category and fuel stay fixed while the unknown vintage can change. Try `140-16` to see what happens when the assessor reports `Combination`. That label gives no single fuel to hold fixed. An unexpected fuel label instead raises an error that includes the building ID.

## Selection and attribution

We accessed the City of Cambridge, Massachusetts open data on December 24, 2026.

- We used a Massachusetts GIS inventory to identify candidate detached houses in the tract with direct assessor area, state use code 101, one or two estimated floors and construction before 2020. We matched parcel location IDs to the City's [parcels](https://data.cambridgema.gov/d/c392-hjk3) and joined the map-lot key to `GISID` in the [FY2024 property database](https://data.cambridgema.gov/d/eey2-rv59). We kept single-unit records.
- [Address points](https://data.cambridgema.gov/d/4ftb-8ne5) linked map-lot keys to [building footprints](https://data.cambridgema.gov/d/5zhg-nwb3). We required a unique link in both directions, at least 80% of the footprint inside its parcel and no other building footprint within 15 cm. We measured distances and areas in Massachusetts Mainland coordinates (EPSG:26986).
- We retained only the six fields above and the City polygons in longitude and latitude, rounded to seven decimal places. The GeoJSON omits addresses, parcel keys and ownership information.

The City's [Open Data Ordinance, §2.126.070(D–E)](https://data.cambridgema.gov/download/tf4d-q3qs/application/pdf#page=5) covers reuse of the open data. The City also identifies the buildings, address points and parcel layers as [PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/). We selected, linked and masked the records for this example.

## Weather

The [2019 weather file](../weather/cambridge-2019.epw) adapts [NASA Langley Research Center POWER Hourly v2.10.6](https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M&community=SB&longitude=-71.15&latitude=42.38&start=20190101&end=20191231&format=EPW), accessed December 24, 2026, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It combines MERRA-2 and CERES SYN1deg data at 42.38° N, 71.15° W. We corrected the EPW header and minute field and capped dew point at dry bulb. The hourly sequence stays in local standard time (UTC−5). The library labels it on the fixed 2018 model calendar.
