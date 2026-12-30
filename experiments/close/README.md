# Component ablations and all-station maps

Run from the repository root. Replace `DATA` with the processed study directory. The branch run supplies the full model's reference predictions and inner-validation epoch counts. All inputs are local.

```bash
python experiments/branch/run.py --data-root DATA --out runs/branch --protocols block --device cuda
python experiments/close/run.py --data-root DATA --branch-root runs/branch --out runs/close --check
python experiments/close/run.py --data-root DATA --branch-root runs/branch --out runs/close --device cuda
```

If the main experiment has already completed, reuse its `runs/branch` directory. Both fixed-head and all-head runs work. Add `--tasks maps` or `--tasks ablation` to run one task, or `--pollutants no2` to process one pollutant. Use `--device cpu --workers 0` for a CPU run. Smoke tests require `--smoke` at both stages and use the first spatial fold. To check the entire workflow on synthetic inputs, run `python run.py demo --out runs/demo` instead.

The runner checks data fingerprints, time indices, station locations, fold assignments, model settings, epoch records and station-hour alignment. Rerun a command with the same arguments to reuse completed stages. Choose a new output directory when changing data, code or training settings. Local outputs include station measurements, even in the interactive maps. Keep these files out of the public repository unless you have permission to distribute them.

## Reconstruction and ablations

The comparison uses the fixed heads from [the main model](../branch/README.md). Each variant starts with the corresponding full network and changes one component in [ablations.py](ablations.py). All variants select their own epochs on the inner validation set, then refit on all outer-visible stations.

| Variant | Change |
|---|---|
| `Full` | Use the fixed head's held-out predictions from the branch run. |
| `FixedNeighbors` | Give the same eight nearest visible neighbors equal weights. Retain the neighborhood mean, spread and inputs to the local gate. |
| `InputConcat` | Concatenate environmental channels at the encoder input and remove the grouped fusion paths. |
| `DirectOutput` | Regress concentration directly. NO₂ uses the fused bottleneck, and O₃ and PM₂.₅ use the fine-resolution decoder. |

The main and ablation experiments share preprocessing, validation splits, neighborhood geometry, masking and fusion code. The local training and prediction files handle variable model inputs and direct regression without background or local contribution outputs.

## Maps

Each all-station model uses the median of the selected epochs from the five spatial folds. It trains on the first 504 hours and reconstructs 108 test hours. GFSC and IDW both retain the 55 station readings. The other 944 cells lack direct measurements. Adjacent-cell drops and radial fits describe spatial patterns. They cannot establish prediction accuracy at those cells.

The typical hour has a network median closest to the median across test hours. The high hour has the highest network median. Earliest ties win, and the typical example must differ from the high example. The hourly contrast averages unobserved edge neighbors for each peak station before averaging tied peaks equally. The radial statistic fits nonincreasing ring means at squared distances 1, 2, 4, 5 and 8. Each centered 5 × 5 window must contain at least two unmonitored cells per ring and variation in both fields. An ineligible hour has missing radial scores.

## Files in `runs/close`

| File | Contents |
|---|---|
| `ablation.csv`, `by_fold.csv` | Table 4 scores, pooled over station-hour pairs and separated by fold |
| `decomposition.csv` | Table 5 mean-shift and centered errors. The mean residual is computed for each fold and hour, then weighted by that group's station count. The two MSE components sum to the pooled MSE. |
| `map_summary.csv` | Table 6 peak-station drops and radial statistics |
| `maps/<pollutant>/fields.npz` | Raw concentration fields, components, station readings and hour indices |
| `maps/<pollutant>/hourly.csv` | Per-hour statistics and selected examples |
| `maps/<pollutant>/viewer.html` | Offline comparison with a shared hourly color scale, optional contours and PNG export |
| `paper/profiles.csv`, `paper/manuscript_profiles.*` | Figure 7 first-hour fields and column means excluding station cells |
| `paper/manuscript_fields.*`, `paper/manuscript_peaks.*` | Figures 9 and 10 for a three-pollutant run |

The generated maps use the numerical study grid. The publication's illustrative road overlay is omitted. The PDF and PNG outputs of smoke runs carry a watermark.

## Tests

```bash
python -m unittest discover -s experiments/close/tests -v
```
