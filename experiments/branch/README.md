# GFSC reconstruction and spatial validation

Run these commands from the repository root. Replace `DATA` with the directory of station readings and gridded predictors. The run directory contains measured values and must stay local.

```bash
python experiments/branch/run.py --data-root DATA --out runs/branch --check
python experiments/branch/run.py --data-root DATA --out runs/branch --device cuda --all-heads
python experiments/branch/verify.py --out runs/branch
```

## Which predictions enter the paper

Each fit uses one pollutant. The model reported as `GFSC` always uses the fixed mapping in [rules.py](rules.py).

| Pollutant | Head | Prediction on unobserved cells |
|---|---|---|
| NO₂ | Background | Spatial background field |
| O₃ | Field | Spatial background field plus a gated local deviation |
| PM₂.₅ | Regional | Regional mean plus a gated local deviation |

A run without `--all-heads` trains the fixed head for each pollutant. Add `--all-heads` to train each of the three heads independently for the structural comparison and the supplementary weighting analysis. The code retains the fixed mapping even if another head has lower test error. The three-head run has 540 fold–pollutant–head combinations across both protocols, each with an epoch selection phase and a fresh refit. Training the fixed heads alone uses 180 combinations.

## Execution and outputs

- `--pollutants no2 o3 pm25` and `--protocols block loso` are the defaults. Supply a subset for a smaller run.
- `--smoke` uses the first fold per protocol, eight training hours and at most two epochs. It still tests on 108 hours. Give smoke tests their own output directory.
- Rerun the same command to resume after interruption. A fixed-head run can be extended with `--all-heads`. Use a fresh directory when changing the data, pollutant list, protocols, source code, or environment.
- Set `--workers 0` for single-process data loading. The study used four workers. Use `--device cpu` for a CPU-only run.
- `run.json` stores the station and time indices, outer and inner folds, settings, versions, and completion status. Check that `completed` is true and `smoke` is false for a complete study run.
- `metrics.csv` reports RMSE, MAE and R² from pooled station–hour errors. Each full protocol contributes 55 × 108 records per pollutant. `folds.csv` includes epoch counts, parameter counts and the elapsed time for selection and refit, including prediction and output operations.
- Under each protocol and pollutant, `held_out.csv.gz` contains aligned station observations, predictions, background and local effect in physical units. `station` is the zero-based index in ascending station grid ID order. `time_idx` indexes the original series and `array_idx` indexes the 720 complete hours.
- Each `fold_XX/HEAD` contains separate selection and refit logs, inner validation predictions and outer test predictions. The verifier recomputes the summary tables from these files and checks the recorded identities, data splits and checksums. It requires NumPy and pandas only.

## Implementation

[raw_data.py](raw_data.py) prepares the 27 × 37 grid, padded to 32 × 40. [feature_audit.py](feature_audit.py) uses float64 reductions on 64 training snapshots to classify covariates. [shared.py](shared.py) defines both protocols. [region_plan.py](region_plan.py) constructs an inner gap using distances and spatial compactness.

[adaptive_neighbors.py](adaptive_neighbors.py) uses the eight nearest available stations. [fusion_final_strict.py](fusion_final_strict.py) encodes grouped covariates and fuses them at multiple resolutions. [regional_model.py](regional_model.py) defines the reconstruction heads, including the spatial background in [spatial_background.py](spatial_background.py) and the centered local contribution in [local_gate.py](local_gate.py).

[train.py](train.py) sets the training schedule and masking curriculum. [fit.py](fit.py) excludes both outer and inner stations when selecting an epoch. It monitors validation RMSE from epoch 66, with patience 15 and an upper limit of 150 epochs. The fresh refit restores inner stations, re-estimates the concentration scaler and uses the selected prefix of the same learning-rate schedule. Outer stations remain hidden throughout. The fixed validation targets and study test set always use separate periods.

Run the model and protocol tests without study data.

```bash
python -m unittest discover -s experiments/branch/tests -v
```
