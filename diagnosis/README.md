# Fault diagnosis on JetHexa

Rebuild the diagnostic accuracy table from [480 physical walks](../data/hardware/README.md). Replay uses the recorded inertial measurements, attitude and LiDAR odometry. All commands run offline from the repository root.

## Replay the released models

Python 3.10 or newer and NumPy are sufficient. The preprocessing script reads the four ZIP files directly.

```sh
python -m pip install "numpy>=1.24"
python diagnosis/preprocess.py --out work/features.npz
python diagnosis/evaluate.py --features work/features.npz --out work/diagnosis --verify
```

`--verify` checks that a shorter history gives the same TCN outputs up to that point. It also compares all 25 time points against [the archived summary](reference.csv). At 1.0 s the expected count is 428 of 480 walks. At 3.0 s it is 472 of 480.

| Output | Contents |
| --- | --- |
| `features.npz` | A 25 Hz sensor grid, 86 decision times, the 210 features per decision, signal quality flags and separate labels |
| `summary.csv` | Leg counts, accuracy, mean absolute errors and walks with fresh measurements for each evaluation time |
| `predictions.csv` | 12,000 walk and time pairs with true and estimated duration, estimated severity and leg identification |

The first three seconds provide a nominal gait reference. Each estimate uses only data received by its decision time, starting at 3.0 s and ending at 20.0 s in 0.2 s increments. The input combines 162 motion features and 48 impact features. The leg label, commanded excursion and actual fault onset support training and scoring only.

## Scoring

For each requested observation duration, replay uses the last decision tick at or before the actual fault onset plus that duration. For example, when the first reduced command occurs at 5.01 s, the 1.0 s evaluation uses the 6.0 s decision and 0.99 s of actual exposure.

- A correct identification requires a fault probability of at least 0.5 and the highest conditional leg probability on the affected leg.
- Duration is the cumulative fault probability multiplied by 0.2 s. The signed error is estimated duration minus elapsed time at the decision tick.
- Severity is one minus the retained fraction, expressed as a percentage. `tcn_pct` uses the leading leg's bounded TCN estimate. `predicted_pct` applies the calibrated readout in `readout.py`. The table uses `predicted_pct` and reports mean absolute error in percentage points.
- Both errors include all 480 walks, including missed detections and incorrect leg predictions. `sensor_ok` flags whether all three streams have gaps of at most 0.5 s in the preceding 3 s. The table retains all rows and records the count of fresh walks in `fresh`.

## Which weights are used?

The [manifest](../data/hardware/manifest.csv) fixes the split and folds. Within each leg and retained fraction, the first 26 walks form the fit set, the next six form the validation set and the final eight form the test set. The 480-walk results combine cross-fitted predictions and held-out predictions. The separate test split contains 96 walks.

| Files in `weights/` | Training walks | Use |
| --- | --- | --- |
| `fold0_seed311.npz` through `fold3_seed311.npz` | Fit walks outside the scored fold | One TCN per fold for the 312 fit walks |
| `fold-1_seed*.npz` | All 312 fit walks | Three TCNs for 72 validation and 96 test walks |
| `fold_model_*.npz` | Matching fit partitions | Leg-specific retained-fraction readouts |
| `native_tcn_480_seed*.npz` | All 480 walks | Three deployment TCNs, excluded from the evaluation above |

Model files contain numerical NumPy arrays. The three seeds are 311, 607 and 911. Ensembles average fault probabilities, conditional leg probabilities and leg-specific retention estimates across seeds.

## Train new models

Install a PyTorch build suitable for your machine. The original training used 55 epochs per model, an AdamW optimizer and within-leg mixup aligned to the observed fault onset. A CPU run is supported. New runs can differ numerically across devices and numerical libraries.

```sh
python -m pip install "torch>=2.1"
python diagnosis/train.py --features work/features.npz --mode both --out work/models
python diagnosis/fit_readout.py --features work/features.npz --weights work/models --out work/models
python diagnosis/evaluate.py --features work/features.npz --weights work/models --readouts work/models --out work/retrained
```

`--mode replay` trains the seven scoring TCNs. `--mode deployment` trains the three full-data TCNs. `--mode both` trains all ten. For a short execution test, add `--device cpu --epochs 1` to the training command and use a separate output folder. The exporter checks PyTorch against NumPy on several sequence prefixes.

The severity readout fits two ridge regressions per leg on windows from 0.4 to 1.6 s after onset. An affine calibration uses the 289 correctly routed fit-set requests in [calibration_requests.csv](calibration_requests.csv). These recorded request times come from the original calibration run and stay fixed during refitting. They are separate from the later CEDI evaluation. The readout uses the predicted leg when scoring each of the 480 walks.

To regenerate only the readouts with the released TCNs, run the following commands.

```sh
python diagnosis/fit_readout.py --features work/features.npz --out work/readouts
python diagnosis/evaluate.py --features work/features.npz --readouts work/readouts --verify
```
