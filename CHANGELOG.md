# Changelog

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Release numbers use the [Semantic Versioning](https://semver.org/spec/v2.0.0.html) format.

## [Unreleased]

### Changed

- Expanded [the example inventory](data/buildings.csv) from four to ten
  dwellings. Rows can now include building type, finished floor area range,
  story count, orientation, and neighboring buildings alongside county,
  vintage, and heating fuel.
- [The inventory script](inventory.py) reads ResStock options as text so
  story counts such as `2` and the label `None` remain observations.
  Only blank cells indicate unknown characteristics.
- Replaced all four [pretrained predictors](README.md#choose-a-predictor)
  with the revised epoch-300 weights and their fitted normalization parameters.
  The filenames are unchanged. For the original weights, use the v0.1.0 tag.

## [0.1.0] - 2026-12-21

### Added

- Seven runnable Python examples covering population sampling, a four-dwelling
  inventory, custom priors, alternative schedules for a specified home,
  annual prediction, weather and HVAC scenarios, and coincident peak demand.
- Four pretrained models with 24 hours of input history, covering full and
  quarter sizes of both the feedforward and GRU architectures.
- A compiled national ResStock sampler, two Chicago weather files, and a
  fully specified dwelling for running the examples without cloud credentials.
- A locked environment pinned to [Building Timeseries Modeling v0.1.0](https://github.com/szvsw/building-timeseries-modeling/releases/tag/v0.1.0)
  with CPU inference by default and optional NVIDIA GPU inference.

[Unreleased]: https://github.com/szvsw/building-timeseries-modeling-examples/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/szvsw/building-timeseries-modeling-examples/releases/tag/v0.1.0
