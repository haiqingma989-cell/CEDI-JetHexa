# CEDI mission policy

Start in the repository root. NumPy is sufficient for the three replay commands. Fitting requires PyTorch. The reference checks used Python 3.12.14, NumPy 2.3.5 and PyTorch 2.7.1 on CPU.

```sh
python policy/infer.py --width 2454 --case LF_20_38_00
python policy/infer.py --verify
python policy/replay.py
```

The first command prints a probability vector every 0.2 s. In this example the first compensation request for LF occurs at 4.8 s. The observation history begins before the first decision at 3.0 s. Each observation contains 47 features. Each row has five alternatives in this order.

| Index | Decision |
| --- | --- |
| 0 | Continue the mission for another observation |
| 1, 2, 3 | Request compensation for LF, LM or LR |
| 4 | Abort the mission |

## Check the comparisons

[Inference](infer.py) scores each policy on its own recorded observation histories. The Bayesian and one-step value-of-information rules restart their belief state at each trial. The DDQN policy averages Q values over three seeds. CEDI uses the deployment calibrator and greedy action selection. The check compares all 97,479 decisions in 5,760 trajectories against their stored actions. The counts and scores below come from the recorded physics outcomes.

| Policy | Successful missions out of 1,440 | Mean return |
| --- | ---: | ---: |
| Bayesian rule | 891 | 58.65 |
| One-step VoI | 950 | 62.62 |
| DDQN | 963 | 63.19 |
| CEDI | 1,106 | 79.91 |

The [matched comparison](../data/simulation/comparison.csv) uses the same case identifiers and method labels. Width codes 2062, 2454 and 2885 refer to 20.62, 24.54 and 28.85 cm. Exact values are in [widths_cm.json](data/widths_cm.json). The 480 motion profiles are reused under different fault conditions during training and evaluation. Earlier cases at 24.54 cm informed the choice of the gate, so this panel does not measure generalization to unseen motion profiles.

[Hardware replay](replay.py) scores 480 uncompensated walks using the archived diagnostic inputs. It ends at the first non-continuation decision, invalid input or safety intervention. The script checks the event, time and, for a correct request, the lag and severity error against [the reference rows](data/hardware_replay.csv). There are 453 correct requests, 12 incorrect requests and 15 safety interventions. At retained fractions of 0.2 and 0.8 the mean lags for correct requests are 0.9821 and 1.5528 s. A replay can establish request timing but cannot show the physical response to a new command.

## Fit the models

```sh
python policy/fit.py --output work/calibration
python policy/train.py --batches 1 --output work/smoke
python policy/train.py --output work/ppo
python policy/infer.py --checkpoint work/ppo/batch40.npz --verify
```

[fit.py](fit.py) uses the 11,035 transitions of an earlier calibration run. It fits the Bayesian filter and VoI components, three DDQN networks and the deployment readout. It also refits five calibration folds of 384 training and 96 held-out profiles each. The script compares each new tensor archive to the released weights. The auxiliary check uses the mean log loss on held-out predictions. On the reference setup, the maximum absolute tensor difference was zero for all six archives.

[train.py](train.py) reconstructs the initial action and value biases from the earlier policy. It then applies the original PPO updates in chronological order to logged on-policy rollouts. Each of the 40 batches uses 12 profiles. For each profile, one decision point was selected by the minimum absolute log-probability gap between continuing and the leading alternative. Four new simulator runs forced the other actions at that point. Those 1,920 additional branches contribute to the auxiliary return-difference loss. The 480 main trajectories supply the PPO updates.

The replay recomputes mission rewards, verifies the sampled actions and behavior probabilities, reconstructs the branch returns, and checks batch statistics. It uses the frozen fold weights in [weights/](weights/), so the calibration command can be run independently. After 1,062 optimizer steps, all parameters matched [batch40.npz](weights/batch40.npz) exactly on the reference setup. Numerical differences across platforms may trigger a check. Leave Python assertions enabled. A changed policy requires new simulator rollouts to evaluate its closed-loop behavior.

## Model and files

[The network](gpat.py) encodes seven groups of state features plus one gait-phase token. Five action queries attend to those tokens through four attention heads. A shared actor scores the actions. The critic uses the mean action representation. [The gate](gate.py) attenuates positive compensation offsets for a potentially mild fault during the first estimated gait cycle when clearance allows further observation. [The baselines and offsets](policies.py) use the same state vectors.

| File | Contents |
| --- | --- |
| [training_cases.csv](data/training_cases.csv), [evaluation_cases.csv](data/evaluation_cases.csv) | Scenario, leg, retained fraction, onset, goal, actuator perturbation and fold. Link trial_id to the [hardware manifest](../data/hardware/manifest.csv). The sensor transfer fold and policy calibration fold serve different purposes. |
| data/calibration.npz | Earlier transition bank used for calibration, baseline fitting and initialization |
| data/ppo_rollouts.npz | Main state vectors, actions, log probabilities, values and per-decision rewards. The start and trace_start arrays delimit decision and physical records. Branch number 5i + a holds the remaining rewards for action a in zero-based episode i, indexed by branch_start. |
| [terminal.json](data/terminal.json), [reward.json](data/reward.json), [reward.py](reward.py) | Outcome fields, reward parameters and the full-course scorer. Each trace row gives elapsed time, position x and y, heading in degrees, estimated lateral position, two bit masks for contact and stance, and a missed-step flag. |
| [training_history.csv](data/training_history.csv) | Original batch statistics and checkpoint digests |
| data/paired_*.npz | The 47-dimensional states x, decisions a, episode offsets start, method and case identifiers, and recorded outcome summaries at each comparison width |
| data/hardware_replay.npz | 480 histories of 86 decision inputs, plus first safety and missing-data timestamps. An infinite timestamp means the event did not occur. |
| weights/ | Initializer tensors, initial and final CEDI checkpoints, five fold readouts and frozen baseline and deployment weights |

All NumPy archives load with allow_pickle=False. The trial labels and injected fault times enter scoring and simulation setup only. The policy receives the observations and gait clock.

## Optional bridge geometry

After the [compensation build](../compensation/README.md) generates a ground-plane world, this command creates the two decks and enables the contact sensor flags.

```sh
python policy/gazebo/build_bridge.py compensation/.build/fault_lab.sdf work/bridge.sdf --width 2454
```

[Bridge geometry](gazebo/bridge.py) and [the simulator safety monitor](gazebo/monitor.py) use metres and radians. Set the monitor's DECK rail_width_m to the same width as the world when integrating it in a new simulator. The default is the training width. The monitor checks projected clearance over 0.28 s. Its 3 cm warning threshold and 1.5 cm emergency threshold are separate from the mission score. The independent monitor may initiate braking without action 4.

The release supports replay from recorded policy inputs, reward reconstruction for training, and generation of the bridge geometry. Full closed-loop mission generation also requires the original Gazebo Fortress integration, vendor robot description, sensor-transfer setup and per-episode orchestration. These are not bundled as an end-to-end simulator. No replay command contacts a robot.
