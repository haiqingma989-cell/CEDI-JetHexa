# JetHexa diagnostic walks

These 480 physical walks are the sensor records used for fault diagnosis and open-loop replay. In each walk the robot used a tripod gait for 20 seconds. A single left leg received a reduced joint command about five seconds after the start. The robot continued walking without compensation.

## Read the data

From the repository root, run either command with Python 3.9 or newer. The unpacker uses only the standard library.

```sh
python data/hardware/unpack.py --verify-only
python data/hardware/unpack.py
```

The first command checks file hashes, archive contents, condition counts, sample counts and labels. The second also writes the walks to `data/hardware/walks/` and preserves any existing files with different content by stopping on a conflict. Use `--output DIRECTORY` for a different location. The four ZIP files occupy about 88 MB and expand to about 212 MB.

To inspect the first trial without expanding any archive, run this from the repository root.

```python
import csv
import io
from pathlib import Path
from zipfile import ZipFile

root = Path("data/hardware")
with (root / "manifest.csv").open(newline="") as f:
    trial = next(csv.DictReader(f))
with ZipFile(root / trial["archive"]) as z:
    with z.open(trial["trial_id"] + "/imu.csv") as raw:
        samples = csv.DictReader(io.TextIOWrapper(raw, encoding="ascii"))
        first = next(samples)
        print(trial["trial_id"], first["trial_t"], first["az"])
```

## Study design and labels

Each leg and retained fraction pair has 40 walks. The same gait settings apply throughout the dataset, with 45 mm stride, 15 mm lift and 0.96 s period. The injected fault scales all three joint commands of one leg relative to the standing posture. An `alpha` of 0.2 retains 20% of nominal excursion, equivalent to 80% degradation. The intervention was defined in command space. Physical torque was not measured.

| Field in [manifest.csv](manifest.csv) | Meaning |
|---|---|
| `id`, `trial_id` | Integer 1–480 and matching anonymous folder name, such as `trial_0001`. Order follows the original diagnostic dataset. |
| `leg` | LF, LM or LR for the left front, middle or rear leg. |
| `alpha` | Fraction of nominal excursion retained, one of 0.2, 0.4, 0.6 and 0.8. Severity is 1 − `alpha`. |
| `onset_s` | Time of the first scaled joint command after the gait command, in seconds. This varies from 5.0047 to 5.0352 s. |
| `split` | Original diagnostic partition, with 312 fit, 72 validation and 96 test walks. Each condition contributes 26, 6 and 8 walks respectively, in acquisition order within the condition. |
| `oof_fold` | Fold held out when generating diagnostic inputs for decision training. Folds 0–3 partition the fit walks into 84, 84, 72 and 72. Validation and test walks are marked −1. |
| `imu_rows`, `attitude_rows`, `trajectory_rows` | Number of recorded rows in each stream, including rows flagged invalid. |
| `archive` | ZIP file containing the trial directory. |

Each `metadata.json` stores the leg in `condition` and the retained fraction in `scale`. The scheduled change is `trigger_s`. For loader compatibility, `measurement_start_monotonic` is rebased to zero and `attenuation.applied_monotonic` equals `onset_s`. Other fields describe completion, the recording window and the tripod command. Use labels only for supervision and scoring. Keep identifiers, splits, condition and injection metadata out of the model inputs.

## Sensor dictionary

All streams use `trial_t` in seconds, measured on the board when a sample was received relative to the initial gait command. Timestamps are independent across the three streams. Join by time within each trial. For a causal replay, use only samples already received by the decision time.

| File | Fields | Interpretation |
|---|---|---|
| `imu.csv` | `ax, ay, az`, `gx, gy, gz` | Raw acceleration including gravity in m/s² and angular velocity in rad/s, in the IMU frame. `kind` is `raw`. |
| `attitude.csv` | `roll_deg, pitch_deg, yaw_deg`, `relative_yaw_deg` | Body angles in degrees, corrected for the IMU mounting transform. Relative yaw accumulates unwrapped changes from the first valid heading. `source` is `/imu`. |
| `attitude.csv` | `qx, qy, qz, qw`, `body_qx, body_qy, body_qz, body_qw` | Sensor and body orientation quaternions, both in x, y, z, w order. |
| `trajectory.csv` | `x, y, z`, `qx, qy, qz, qw` | Position in metres and orientation in the odometry frame, estimated by `rf2o_laser_odometry` from 2D LiDAR. |
| `trajectory.csv` | `vx, vy, vz`, `wx, wy, wz` | Reported linear velocity in m/s and angular velocity in rad/s in the child frame. |

All files carry the original `valid` flag. The released walks contain **465,182 raw IMU samples, 465,148 attitude samples and 95,838 odometry samples**. Of the odometry rows, 92 are flagged invalid. Retain the flag when inspecting gaps and exclude invalid rows from model inputs. Sampling times and measurement values keep their recorded precision. No rows were inserted or interpolated in the archives.

The public subset omits wall-clock timestamps, original run identifiers, machine-specific metadata, covariance arrays, duplicate channels and logs. It contains no camera images, room maps or raw laser scans. The per-trial identifiers, labels, partitions and onset times were checked against the training index and the decision replay index.
