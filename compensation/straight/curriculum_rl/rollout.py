"""Sensor-driven, on-policy compensation rollouts in calibrated lockstep Gazebo."""
import json
from pathlib import Path

import numpy as np

from straight.controller import LineObserver, StraightPolicy, joint_command, wrap
from straight.continuous_compensation.plant import LEGS, plant_for
from straight.continuous_compensation.policy import policy_for


OBS_DIM = 12
CONTROL_TICKS = 12
SENSOR_SCALE = np.array([.06, .35, .10, .06, .45])
RESIDUAL_SPAN = np.array([.09, .25, .22])
ACTION_RATES = np.array([.8, 1.35, 1.35])


def actor_observation(state5, diagnosed_leg, diagnosed_retained, last_command):
    """All actor inputs exist at the board: measured motion, diagnosis, previous gait command."""
    normalized = np.asarray(state5, dtype=float) / SENSOR_SCALE
    leg = [float(diagnosed_leg == name) for name in LEGS]
    obs = np.r_[np.clip(normalized, -4., 4.), leg, (diagnosed_retained-.5)/.3, last_command]
    if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all() or diagnosed_leg not in LEGS:
        raise ValueError("Invalid compensation observation")
    return obs.astype(np.float32)


def residual_command(baseline, previous, residual, turn_limit, dt):
    """Apply a bounded residual then retain the original actuator-side slew and range limits."""
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (3,) or not np.isfinite(residual).all() or np.any(np.abs(residual) > 1.000001):
        raise ValueError("Actor must return three finite normalized actions in [-1, 1]")
    lower = [-.20, -turn_limit, -.76]
    upper = [.30, turn_limit, .76]
    desired = np.clip(baseline + RESIDUAL_SPAN*residual, lower, upper)
    return previous + np.clip(desired-previous, -ACTION_RATES*dt, ACTION_RATES*dt)


def transition_reward(y, yaw, dx, duration, command, delta_command):
    """Integrated physical tracking cost; progress evaluated over one control interval."""
    speed = dx/duration
    travel_cost = abs(speed-.072)/.072
    cost = (np.mean(np.abs(y))/.04 + np.mean(np.abs(yaw))/.17 + .8*travel_cost
            + 3.*np.mean(np.maximum(0., np.abs(y)-.10))/.05
            + .08*np.mean(np.abs(command)) + .12*np.mean(np.abs(delta_command)))
    return float(duration*(1.-cost))


class World:
    """One client per independent Gazebo port. Reset physics and both sensors between episodes."""
    def __init__(self, port, urdf, calibration_path, baseline_policy_path):
        from backend.client import GazeboClient
        from identification.actuator import CalibratedClient
        from rl.train import Reference
        from validation.recovery.controller import lateral_basis

        self.calibration = json.loads(Path(calibration_path).read_text(encoding="utf8"))
        self.baseline = json.loads(Path(baseline_policy_path).read_text(encoding="utf8"))
        self.urdf = Path(urdf)
        self.ref = Reference(self.urdf, 21.)
        self.basis = lateral_basis(self.ref, self.urdf)
        self.client = GazeboClient(port=int(port))
        self.nominal = CalibratedClient(self.client, self.ref.neutral, self.ref.lower, self.ref.upper,
                                        self.calibration["nominal"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    def rollout(self, case, act):
        """act=None disables compensation. A zero residual runs the frozen feedback baseline."""
        from identification.actuator import CalibratedClient
        from rl.train import DT, MOTOR_ON, rpy
        from validation.live_imu import LiveIMU
        from validation.rf2o.live import LiveOdometry

        leg, retained = case["leg"], float(case["retained"])
        onset, delay, duration = (float(case[k]) for k in ("onset_s", "delay_s", "duration_s"))
        if not np.isfinite([onset, delay, duration]).all() or not (0 <= onset <= onset+delay < duration):
            raise ValueError("Invalid onset, delay or episode duration")
        ticks = round(duration/DT)
        fault = int(np.ceil(onset/DT-1.e-9))
        gate = int(np.ceil((onset+delay)/DT-1.e-9))
        if ticks > len(self.ref.q) or gate >= ticks:
            raise ValueError("Requested episode lies outside the gait reference")
        ref = self.ref
        sim = CalibratedClient(self.client, ref.neutral, ref.lower, ref.upper,
                               plant_for(leg, retained, self.calibration))
        control = None
        if act is not None:

            diagnosed_leg = case["estimated_leg"]
            diagnosed_retained = float(case["estimated_retained"])
            control = StraightPolicy(policy_for(diagnosed_leg, diagnosed_retained, self.baseline))
        self.nominal.reset(ref.neutral)
        for _ in range(50):
            self.nominal.step(ref.neutral, MOTOR_ON)
        obs_history, raw_actions, commands, rewards = [], [], [], []
        xs, ys, yaws = [], [], []
        command = np.zeros(3)
        previous_command = command.copy()
        post_begin = interval = None
        interval_x = 0.
        control_dt = CONTROL_TICKS*DT
        with LiveIMU(self.urdf) as imu, LiveOdometry() as lidar:
            for i in range(25):
                state = self.nominal.step(ref.neutral, MOTOR_ON)
                stamp = (i+1)*DT
                imu.step(stamp, state)
                lidar.step(stamp, state)
            if imu.attitude is None or lidar.current is None:
                raise RuntimeError("Standing IMU and RF2O reference required")
            origin = np.asarray(state["position"][:2]).copy()
            yaw_origin = rpy(state["quaternion"])[2]
            c, s = np.cos(yaw_origin), np.sin(yaw_origin)
            line = LineObserver(imu.attitude[2], (*lidar.current[0], lidar.current[1]), 1.)
            line.observe_imu(imu.last_clock, imu.attitude[2])
            line.observe_odom(lidar.last_source_s, *lidar.current[0], lidar.current[1])
            for k in range(ticks):
                if k >= gate and (k-gate) % CONTROL_TICKS == 0:
                    interval = k
                    interval_x = xs[-1] if xs else 0.
                    if post_begin is None:
                        post_begin = k
                    previous_command = command.copy()
                    if control is not None:
                        if stamp-line.t_odom > .55 or stamp-line.t_imu > .20:
                            raise RuntimeError("Stale RF2O or IMU input at compensation update")
                        motion = line.state()
                        observed = actor_observation(motion, diagnosed_leg, diagnosed_retained, command)
                        residual = np.asarray(act(observed), dtype=float)
                        base = control.update(*motion, dt=control_dt)
                        command = residual_command(base, previous_command, residual, control.turn_limit, control_dt)
                        obs_history.append(observed.copy())
                        raw_actions.append(residual.copy())
                        commands.append(command.copy())


                q = joint_command(ref.q[k], ref.neutral, self.basis[k % len(self.basis)], command,
                                  diagnosed_leg if control is not None and k >= gate else None, attenuation=1.)
                if k >= fault:
                    start = 3 * LEGS.index(leg)
                    sl = slice(start, start+3)
                    q[sl] = ref.neutral[sl]+retained*(q[sl]-ref.neutral[sl])
                client = sim if k >= fault else self.nominal
                state = client.step(np.clip(q, ref.lower, ref.upper), MOTOR_ON)
                stamp = (25+k+1)*DT
                imu.step(stamp, state)
                line.observe_imu(imu.last_clock, imu.attitude[2])
                odom = lidar.step(stamp, state)
                if odom is not None:
                    line.observe_odom(lidar.last_source_s, *odom[0], odom[1])
                dx, dy = np.asarray(state["position"][:2])-origin
                roll, pitch, heading = rpy(state["quaternion"])
                xs.append(c*dx+s*dy)
                ys.append(-s*dx+c*dy)
                yaws.append(wrap(heading-yaw_origin))
                fallen = max(abs(roll), abs(pitch)) > .92
                last = k+1 == ticks
                if interval is not None and (k+1-interval == CONTROL_TICKS or fallen or last):
                    reward = transition_reward(ys[interval:], yaws[interval:], xs[-1]-interval_x,
                                               (k+1-interval)*DT, command, command-previous_command)
                    if last or fallen:
                        reward -= abs(ys[-1])/.045 + abs(yaws[-1])/.20
                    if fallen:
                        reward -= 100.
                    rewards.append(reward)
                    interval = None
                if fallen:
                    break
        total = float(sum(rewards)) if rewards else -100.
        post = ys[post_begin:] if post_begin is not None else []
        info = dict(completed=bool(not fallen and len(xs) == ticks), fell=bool(fallen), elapsed_s=len(xs)*DT,
                    terminal_y_cm=float(ys[-1]*100), terminal_yaw_deg=float(np.rad2deg(yaws[-1])),
                    forward_m=float(xs[-1]), post_rms_y_cm=float(100*np.sqrt(np.mean(np.square(post)))) if post else None,
                    episode_return=total, takeover_s=gate*DT if control is not None and post else None)
        return dict(obs=np.asarray(obs_history, dtype=np.float32).reshape(-1, OBS_DIM),
                    actions=np.asarray(raw_actions, dtype=np.float32).reshape(-1, 3),
                    commands=np.asarray(commands, dtype=np.float32).reshape(-1, 3),
                    rewards=np.asarray(rewards, dtype=np.float32) if control is not None else np.empty(0, dtype=np.float32),
                    x_m=np.asarray(xs), y_m=np.asarray(ys), yaw_rad=np.asarray(yaws), info=info)
