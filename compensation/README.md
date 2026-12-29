# Residual gait control

The controller receives a selected leg, an estimated retained fraction and measured body motion. [Feedback](straight/controller.py) computes stride, turning and lateral commands. A 12-input actor adds a bounded correction. [The rollout code](straight/curriculum_rl/rollout.py) applies magnitude and slew limits before mapping the result to gait commands. Updates are 0.24 s apart. The simulator advances in 0.02 s control steps.

## Reproduce the deployed residual actor

Run from the repository root with NumPy. This step needs no robot or simulator.

```sh
python compensation/fit.py --output work/residual_actor.npz
```

The script starts from [the warm-start actor](weights/warm_start.npz) and replays 40 updates in order, using the recorded behavior policy log probabilities, critic estimates, latent actions, observations and rewards in `rollouts.npz`. Each batch contains 12 episodes. The final 22,354 transitions cover 433 episodes with eligible interventions and 47 separate controller practice episodes. Practice uses a supplied leg and a noisy severity estimate. It contributes no extra successful mission to the comparison.

[Training cases](training_cases.csv) links each episode to its hardware motion profile. `sensor_alpha` is the retained fraction in the source walk. `alpha` is the simulated condition. The `practice` flag marks the separate practice episodes. Offsets in the archive delimit the transitions of each episode. The comparison target [actor.npz](weights/actor.npz) is the frozen controller used during CEDI experiments.

The earlier [curriculum training](straight/curriculum_rl/train.py) used four retained-fraction anchors (0.8, 0.6, 0.4 and 0.2). The files with the `stage1_` prefix document that earlier 96-episode run. The final fit above begins from a later saved warm start. The release covers that final fit and the original curriculum implementation. Intermediate pretraining experiments are outside its scope. Archived checkpoint hashes refer to the training environment before source cleanup and data minimization.

## Optional Gazebo training

The [Gazebo Fortress plugin](backend/FaultSystem.cc), [world generator](backend/prepare_world.py), [sensor adapters](validation/), [actuator model](identification/actuator.py), [feedback parameters](weights/policy.json) and [calibrated actuator anchors](weights/calibration.json) are included. The following path trains the earlier flat-ground controller. It requires the original simulator environment.

1. Use Ubuntu with ROS 2 Humble, the Gazebo Fortress development libraries, CMake, a C++17 compiler, Eigen, ROS messages and TF packages, the Madgwick IMU filter, xacro, Python, NumPy and SciPy. Source the ROS and JetHexa simulation workspaces.
2. Supply the JetHexa description package including the URDF and meshes. The 48-sample tripod command table plus standing pose is included. To regenerate it with the vendor SDK, use `python3 backend/export_vendor_tripod.py --driver PATH` from this directory.
3. Supply the board-specific RF2O sources in one directory. The build expects `rf2o.CLaserOdometry2D.cpp`, `rf2o.CLaserOdometry2D.hpp`, `rf2o.CLaserOdometry2DNode.cpp` and `rf2o.CLaserOdometry2DNode.hpp`. This version adds scan normalization and lateral velocity output to [RF2O](https://github.com/MAPIRlab/rf2o_laser_odometry). See [reference hashes](rf2o.sha256). Vendor packages and the RF2O source snapshot must be obtained separately.
4. Run these commands from the repository root with absolute paths to the external inputs.

```sh
cd compensation
export JETHEXA_DESCRIPTION=/path/to/jethexa_description
export RF2O_SNAPSHOT=/path/to/board_rf2o
bash build.sh
bash run.sh train
bash run.sh evaluate
```

The launcher creates three local worlds on UDP ports 9910–9912 and stores its models under `.build/run`. Change the ports with `GAZEBO_TRAIN_PORTS` if necessary. The [bridge generator](../policy/gazebo/build_bridge.py) can modify the generated ground-plane SDF for the mission-level task. Robot credentials, live actuator drivers and launch commands for physical hardware are excluded.
