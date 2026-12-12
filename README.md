# CoBRA and WildVitals-Sim: journal robustness study

This folder holds the code for the journal manuscript. It extends the conference version with:
- two new baselines: a personal z-score rule and an Isolation Forest;
- replication on independently simulated datasets;
- one-factor-at-a-time sensitivity analysis;
- an alarm-threshold sweep;
- per-species results;
- paired statistical tests.

## Requirements
Python 3.11 or newer, with numpy, pandas, scikit-learn, scipy and matplotlib.

## Reproduce everything
```
# 1. Reference dataset (identical to the conference paper)
OUT=../data/base_s2026 python simulate.py

# 2. Replicate and perturbed datasets
SIM_SEED=7  OUT=../data/base_s7  python simulate.py
SIM_SEED=99 OUT=../data/base_s99 python simulate.py
SIGNAL=0.75 OUT=../data/signal_0.75 python simulate.py   # likewise SIGNAL=0.5
NOISE=1.5   OUT=../data/noise_1.5   python simulate.py   # likewise NOISE=2.0
MISSING=3.0 OUT=../data/missing_3.0 python simulate.py
INDVAR=2.0  OUT=../data/indvar_2.0  python simulate.py
DRIFT=3.0   OUT=../data/drift_3.0   python simulate.py

# 3. Experiments (about 15 min for a full run, about 5 min for a sensitivity run, on 2 CPU cores)
DATA_DIR=../data/base_s2026 TAG=base_s2026 python experiment.py 0
./run_queue.sh        # all replicate, sensitivity and calibration runs

# 4. Tables, statistics and figures for the manuscript
python make_tables.py
python fig_tradeoff.py
python fig_robust.py
```

## Simulator settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| SIM_SEED | 2026 | Random seed |
| SIGNAL | 1.0 | Scales the physiological offsets of disease and confinement |
| NOISE | 1.0 | Scales physiological (autoregressive) noise and temperature-sensor noise |
| MISSING | 1.0 | Scales missing-data rates (10% HR, 3% Tb, 8% GPS) |
| INDVAR | 1.0 | Scales between-animal variation in baseline HR and Tb |
| DRIFT | 1.0 | Scales temperature-logger drift |
| OUT | data | Output folder |

## Experiment settings
| Variable | Default | Meaning |
|---|---|---|
| DATA_DIR | data | Folder of the dataset to evaluate |
| CAL_DAYS | 7 | Calibration days used to fit personal baselines |
| METHODS | all | Comma-separated list of methods to run |
| TAG | s<seed> | Name used for the result files |

Results are written to `results/results_<TAG>.json` (metrics, per-fold scores, threshold sweep, per-species) and `results/pred_<TAG>.npz` (window-level outputs).

Default settings reproduce the conference-paper dataset and results exactly.
