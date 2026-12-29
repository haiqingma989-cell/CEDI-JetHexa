"""Causal IMU observations from the running Gazebo world and the ROS Madgwick filter."""
import json
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from .sensor_model import CACHE, HERE, ideal_imu, mount


class LiveIMU:
    def __init__(self, urdf, executable=None):
        self.offset, self.mount = mount(urdf)
        timing = json.loads((HERE/"sensor_timing.json").read_text())["metrics"]
        self.period = 1. / timing["raw"]["trial_hz_p10_p50_p90"][1]
        calibration = json.loads((HERE/"results/imu_conversion.json").read_text())
        self.gyro_bias = np.array(calibration["gyroscope"]["b"])
        self.process = subprocess.Popen(
            [str(executable or CACHE/"tmp/imu_filter_replay")], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, bufsize=1)
        self.previous = None
        self.mid = None
        self.next_clock = None
        self.start_clock = None
        self.attitude = None
        self.gyro = None

    def send(self, values):
        self.process.stdin.write(" ".join(f"{v:.12g}" for v in values) + "\n")
        self.process.stdin.flush()

    def step(self, t, state):
        """Return the most recent available attitude (rad) and uncorrected gyro (rad/s)."""
        frame = (t,state["quaternion"],state["linear_velocity"],state["angular_velocity"])
        previous, self.previous = self.previous, frame
        if previous is None:
            return
        times, qs, vs, ws = (np.asarray(pair) for pair in zip(previous,frame))
        mid, measurement, orientation = ideal_imu(times,qs,vs,ws,self.offset,self.mount)
        stamp, clean = mid[0], measurement[0]
        if self.mid is None:
            self.start_clock = self.next_clock = stamp
            self.send([*orientation.as_quat()[[3,0,1,2]],.1])
        if self.next_clock <= stamp + 1.e-10:
            if self.mid is not None:
                last_stamp, last_clean = self.mid
                fraction = (self.next_clock-last_stamp)/(stamp-last_stamp)
                sample = last_clean + fraction*(clean-last_clean)
            else:
                sample = clean
            interval = 0. if self.next_clock == self.start_clock else self.period
            self.send([interval,*sample])
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("ROS Madgwick stream ended before returning orientation")
            imu = Rotation.from_quat(np.fromstring(line,sep=" "))
            self.attitude = (imu*self.mount.inv()).as_euler("xyz")
            self.gyro = sample[3:]-self.gyro_bias
            self.last_clock = self.next_clock
            self.next_clock += self.period
        self.mid = stamp,clean

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.process.stdin.close()
        finally:
            self.process.stdout.close()
            rc = self.process.wait()
        if rc and exc is None:
            raise RuntimeError(f"ROS Madgwick filter exited with status {rc}")
