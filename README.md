# GFSC

**Reconstructing air pollutant concentration fields at a single time from sparse monitoring data**

Jun Cui, Lingfang Li, Weijian Hu and Ke Han

[Results](paper/RESULTS.md) · [Data format](data/README.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [License](LICENSE)

GFSC reconstructs an hourly concentration field from sparse station readings and environmental covariates for the same hour. Each pollutant has its own model. The network learns how much each nearby station contributes to an unobserved cell, fuses grouped environmental features at multiple resolutions, and estimates a background and, where applicable, a gated local deviation. IDW is evaluated separately. No IDW field or target-cell concentration history is required as a network input.

## Study results

The study used 55 stations in central Chengdu, China, in March 2022. Each validation protocol covers 5,940 held-out station-hours per pollutant. Values below are pooled RMSE in µg m⁻³.

| Pollutant | Fixed reconstruction | Five spatial blocks | Leave one station out |
| --- | --- | ---: | ---: |
| NO₂ | Spatial background | 3.8017 | 3.5136 |
| O₃ | Spatial background with local deviations | 4.4332 | 4.2703 |
| PM₂.₅ | Regional mean with local deviations | 9.7699 | 9.2498 |

[Compare GFSC with all 15 baselines](paper/RESULTS.md). The [paper](paper/) folder contains aggregate results, reference settings and station partitions. Run this check with Python alone to verify counts, fixed-model consistency and the error decomposition across the supplied tables.

```bash
python tools/check_tables.py
```

## Run an example

Use Python 3.12 in a dedicated environment. For GPU training, install a compatible CUDA build of PyTorch first. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py demo --out runs/demo
```

The CPU example creates synthetic NO₂ arrays, fits three reconstruction heads, compares IDW and KNN, runs three ablations and produces maps. It uses the first spatial block and shortened training. Open `runs/demo/close/maps/no2/viewer.html` locally to compare hourly fields. Synthetic scores serve only to test the software. Allow at least 2 GB of free space for a one-pollutant demonstration.

## Reproduce the study

The study inputs are available by request through the [source dataset publication](https://doi.org/10.1016/j.ipm.2025.104474). See the [array and grid specifications](data/README.md) before running. The repository does not distribute the Chengdu measurement arrays, per-station predictions or trained checkpoints.

Replace `DATA` with the processed input directory. Run the preflight check first. Choose the fixed models alone or the full study workflow.

```bash
python run.py check --data-root DATA --out runs/check
python run.py model --data-root DATA --out runs/models --device cuda --workers 4
python run.py paper --data-root DATA --out runs/paper --device cuda --workers 4
```

`paper` includes the fixed models. You can skip `model` if you plan to run `paper`. The full study trains three candidates independently for each pollutant and fold, then runs the baselines, ablations, mapping and supplementary analyses. This is a substantial GPU workload. Use `--smoke` and a separate output folder for a short trial.

| Component | Entry point |
| --- | --- |
| Input processing, adaptive neighbors, grouped fusion and reconstruction | [GFSC](experiments/branch/README.md) |
| Six spatial estimators, three tree ensembles and six neural comparators | [Baselines](experiments/bench/README.md) |
| Ablations, full-field mapping and local spatial statistics | [Ablations and maps](experiments/close/README.md) |
| Pooled validation, per-site errors, weighting controls and computational cost | [Reporting](tools/summarize.py) |
| Paper tables, figures, environment and verification commands | [Reproduction guide](docs/REPRODUCIBILITY.md) |

## Data handling and citation

Keep the `runs/` directory local. It can contain station observations, derived predictions, cache files and maps with measured values. The [MIT license](LICENSE) applies to the software. Access and redistribution of the study data are governed by their providers. See [CITATION.cff](CITATION.cff) for software attribution.
