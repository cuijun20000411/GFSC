# Station-level baselines

Run these commands at the repository root. Replace `DATA` with a directory in the format described in the main README. The baseline runner uses the data preparation, station assignment, masks, and fold generators from [../branch](../branch). It fits models from the supplied arrays without reading any archived predictions.

## Run

```bash
python experiments/bench/run.py --data-root DATA --out runs/bench
```

This runs all 15 baselines for NO₂, O₃, and PM₂.₅ under both validation protocols. To check the input and scoring path on CPU, run a subset in a separate directory.

```bash
python experiments/bench/run.py --data-root DATA --out runs/bench-smoke --pollutants no2 --protocols block loso --methods IDW KNN --device cpu --smoke
```

* `--smoke` selects the first fold of each requested protocol. It keeps all 108 test hours, limits tree and neural training to eight hours, uses two trees per ensemble, and caps neural selection at two epochs. Use these outputs only for software checks.
* `--methods` takes one or more names from the table below. Each completed run exports the requested columns. Include all names needed for the same comparison in one invocation. Compatible completed folds are reused within the same output directory.
* `--device` accepts `auto`, `cpu`, or `cuda`. The neural networks use the selected device. The classical and tree methods use CPU. Set `--jobs` for tree threads, `--workers` for data loading, and `--save-weights` to keep refitted neural networks. The original training batch size is 32.
* Install scikit-learn for the tree estimators and XGBoost for `XGBoost`. The numerical and neural dependencies are listed in the main environment file. Ordinary kriging uses SciPy.

## Methods

| CLI name | Computation |
| --- | --- |
| `IDW` | Inverse-distance weighting with candidate exponents 1, 1.5, and 2. |
| `KNN` | Inverse-distance weighted average of the nearest 3, 4, 6, or 8 sites. |
| `Kriging` | Ordinary kriging with a spherical variogram fitted to six lag bins for each hour. |
| `RBF` | Linear radial basis functions with smoothing 0.1. |
| `Nearest` | Closest visible station, breaking distance ties by station index. |
| `SpatialMean` | Hourly mean over visible stations. |
| `ExtraTrees`, `RandomForest` | 300 trees, feature fraction 0.7, minimum leaf size 2. |
| `XGBoost` | 400 trees, depth 6, learning rate 0.03, row and column fractions 0.8. |
| `NeighborTransformer` | Transformer over eight station value–distance pairs. Auxiliary features include the inverse-distance mean, mean, standard deviation, minimum, maximum, target coordinates, and local covariates. |
| `BSA_TNP26` | Single-hour BSA-TNP adaptation. Six kernel regression blocks use radial spatial biases and online softmax over chunks of 32 keys. See [Jenson et al.](https://proceedings.mlr.press/v300/jenson26a.html). |
| `ViTNP25` | Single-hour ViTNP adaptation. A 6 × 8 pseudo-token grid, four self-attention layers, and local decoding from neighboring tokens. See [Ashman et al.](https://proceedings.mlr.press/v267/ashman25a.html). |
| `SparseGridCNN`, `CovUNet`, `PConvUNetCov` | Sparse-grid CNN, covariate U-Net, and partial-convolution U-Net with covariates. |

IDW and KNN use validation-hour MAE with each visible station excluded in turn to choose a hyperparameter within each outer fold. Tree predictors exclude the current training target from their neighbor features. The two transformer neural process adaptations are independent PyTorch implementations trained from scratch. The test prediction is the Gaussian mean. Pointwise comparators are scored at station locations only.

Neural comparators alternate random and contiguous masks. Epoch selection withholds disjoint inner stations and starts at epoch 66, with patience 15 and a cap of 150 epochs. Refitting starts from the same seed and restores the inner stations while keeping the outer holdout hidden. Neighbor Transformer uses a constant learning rate. The remaining models use the corresponding prefix of the original OneCycle schedule.

## Output and tests

Each `<out>/<protocol>/<pollutant>/` directory contains:

* `held_out.csv.gz` with `fold,station,time_idx,true` and a column for each selected method. A complete protocol covers 55 stations × 108 test hours. Join on all three index columns and verify that the observed concentrations agree before comparing with GFSC.
* `metrics.csv` with RMSE, MAE and R² calculated over all held-out rows in the original concentration units without clipping.
* `run.json` with the fold plan, run settings, and completion flag. Use results only after `complete` is true.
* `folds/` with cached predictions, fit records, and optional neural weights.

The generated output tree contains observations and derived files. Keep it private unless redistribution is authorized.

```bash
python -m unittest discover -s experiments/bench/tests -v
```
