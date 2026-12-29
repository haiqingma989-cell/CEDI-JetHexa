# CEDI on JetHexa

**Clearance- and Evidence-Driven Intervention (CEDI)** helps JetHexa, a six-legged robot, respond to leg faults while crossing a narrow bridge. It uses IMU and LiDAR measurements to estimate which leg is affected and how close the robot’s feet will come to the edge. Every 0.2 seconds, CEDI decides whether to keep walking and gather more evidence, request gait compensation, or abort the mission.

[Quick start](#quick-start) · [Platforms](#platforms-and-dependencies) · [Sensor data](data/hardware/) · [Diagnosis](diagnosis/) · [CEDI policy](policy/) · [Gait control](compensation/) · [Experiments](#reproduce-the-paper-results)

## Quick start

Python 3.10 or later and NumPy are sufficient for the replay checks. All commands below run from the repository root. No robot, simulator or GPU is required for this section.

```sh
git clone https://github.com/haiqingma989-cell/CEDI-JetHexa.git
cd CEDI-JetHexa
python -m pip install -r requirements.txt
python verify.py
```

The verifier checks the four sensor archives, reconstructs diagnostic features, evaluates the supplied models, replays decisions and checks the experiment tables. It writes generated files under `work/`. To see the five action probabilities for one recorded case, run the following command.

```sh
python policy/infer.py --width 2454 --case LF_20_38_00
```

## Platforms and dependencies

The table lists the systems used for the original experiments and the release checks. A CPU with Python 3.10 or later and NumPy 1.24 or later is sufficient for `python verify.py`.

| Task | Platform used | What runs there |
|---|---|---|
| Replay and verification | Windows 11 x64, Python 3.12.14, NumPy 2.3.5 | The quick start checks the archived walks, policy decisions and results. The separate PPO training replay was verified on CPU with PyTorch 2.7.1. |
| Training | Intel Core i5-13500, 64 GB RAM, NVIDIA GeForce RTX 5080 | The diagnostic networks trained on the GPU. CEDI used seven parallel simulation environments and CPU policy updates. |
| Physics simulation | Ubuntu 22.04 in VMware, ROS 2 Humble, Gazebo Fortress 6.16.0 (`ignition-gazebo6`) | Gazebo simulates JetHexa dynamics. The plugin applies joint torques and reads joint states. |
| Onboard inference | JetHexa, Raspberry Pi 5, 8 GB RAM, ROS 2 Humble | Fault diagnosis and mission decisions ran at 5 Hz. The IMU and LiDAR odometry streams were recorded at approximately 48 Hz and 10 Hz, respectively. |

The [Gazebo plugin](compensation/backend/CMakeLists.txt) requires CMake 3.16 or later, a C++17 compiler, `ignition-gazebo6` and `ignition-plugin1`. The [Gazebo setup guide](compensation/README.md#optional-gazebo-training) lists the ROS dependencies, vendor robot model and RF2O sources for the earlier flat-ground controller. The [mission policy guide](policy/README.md) explains which additional components are needed for new closed-loop bridge trials. Replaying the archived trials does not launch Gazebo.

## Reproduce the paper results

The hardware data in this release cover 480 uncompensated JetHexa walks used for fault diagnosis and offline decision replay. The commands below reproduce only the results listed here, using these walks and the archived simulation runs.

| Paper | Data and method | Command |
|---|---|---|
| Fig. 5 and Table VI | [Fault diagnosis](diagnosis/) on 480 recorded walks | `python diagnosis/preprocess.py --out work/features.npz` followed by `python diagnosis/evaluate.py --features work/features.npz --verify` |
| Section V-B | [First requests](policy/replay.py) from 480 recorded decision histories | `python policy/replay.py` |
| Fig. 6 and Table IX | [Four policies](policy/) on the same 1,440 simulated scenarios | `python policy/infer.py --verify` |
| Figs. 6 and 7 | [Mission outcomes and sensitivity](data/simulation/) at 12 deck widths | `python data/simulation/check.py` |

The two simulation panels share 1,440 CEDI runs. Together they contain 10,080 distinct outcomes. The comparison and sensitivity CSV files each have 5,760 rows. To regenerate the outcome plot, install Pillow and run `python data/simulation/plot.py`.

## Train and refit

Install PyTorch for the diagnostic networks, calibration and policy training. Run `python verify.py` first to build the feature file.

```sh
python -m pip install "torch>=2.1"
python diagnosis/train.py --features work/features.npz --mode both --out work/models
python diagnosis/fit_readout.py --features work/features.npz --weights work/models --out work/models
python policy/fit.py --output work/calibration
python policy/train.py --output work/ppo
python policy/infer.py --checkpoint work/ppo/batch40.npz --verify
python compensation/fit.py --output work/residual_actor.npz
```

- The [diagnostic pipeline](diagnosis/) trains temporal convolutional networks from sensor histories. Evaluation combines out-of-fold predictions on fit walks and predictions on held-out walks. The test split contains 96 walks. Deployment models use all 480.
- The [mission policy](policy/) replays 40 PPO updates using logged on-policy rollouts and alternative first-action returns. The checks also cover Bayesian, one-step value-of-information and DDQN baselines.
- The [residual controller](compensation/) reproduces the final fit from a saved warm start and 22,354 transitions. The optional Gazebo instructions list the external ROS, JetHexa model and RF2O dependencies.

## Scope and interpretation

**Physical data.** The [walk manifest](data/hardware/manifest.csv) covers the left front (LF), middle (LM) and rear (LR) legs. Each leg has 40 repetitions at each of four retained joint excursions. For a retained fraction of 0.2, severity is 80%. The public records contain time-aligned sensor streams on their original independent clocks, with relative times, validity flags and anonymous IDs. The [data dictionary](data/hardware/) explains the fields and units.

**Simulation.** Training and evaluation reuse motion profiles under different fault conditions. The available histories reproduce decisions and reported outcomes. Testing a changed policy in closed loop requires new simulator runs. The release includes the project’s controller and simulator components. The complete lab environment, physical robot interface and vendor assets are external.
