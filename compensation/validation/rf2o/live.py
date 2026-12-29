"""Causal rotating LaserScan and persistent JetHexa RF2O matching in a physics loop."""
from collections import deque
import json
import os
import select
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .range_replay import BEAMS, CACHE, EXE, HERE, lidar_mount, render


class LiveOdometry:
    """Give each new walk a fresh instance and step it at the physics observation rate."""

    def __init__(self, executable=None, expose_scans=False):
        params=json.loads((HERE.parent/"sensor_timing.json").read_text())["metrics"]["trajectory"]
        self.rate=params["trial_hz_p10_p50_p90"][1]
        self.period=1./self.rate
        self.latency=params["source_to_receipt_s_p10_p50_p90"][1]
        self.offset,self.mount=lidar_mount()
        self.frames=deque()
        self.pending=deque()
        self.expose_scans=expose_scans
        self.pending_scans=deque()
        self.last_scan=None
        self.index=0
        self.start=None
        self.last_source_s=None
        self.last_receipt_s=None
        self.current=None
        self.twist=None
        self.process=None
        log_root=CACHE/"tmp"
        log_root.mkdir(parents=True,exist_ok=True)
        self.logs=tempfile.TemporaryDirectory(prefix="live_rf2o_",dir=log_root)
        env={**os.environ,"ROS_LOG_DIR":self.logs.name,"ROS_LOCALHOST_ONLY":"1",
             "ROS_DOMAIN_ID":"181","RCUTILS_LOGGING_USE_STDOUT":"0"}
        try:
            self.process=subprocess.Popen([str(executable or EXE),"--ros-args","--log-level","error"],
                            env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            text=True,bufsize=1)
            config=np.r_[BEAMS,0.,2*np.pi/BEAMS,self.offset,self.mount.as_euler("xyz")]
            self.process.stdin.write(" ".join(f"{v:.12g}" for v in config)+"\n")
            self.process.stdin.flush()
        except BaseException:
            self.close()
            raise

    def _scan(self,first):
        t,xyz,quat=(np.asarray(item) for item in zip(*self.frames))
        ranges=render(t,xyz,Rotation.from_quat(quat),np.array([first]),self.rate,self.offset,self.mount)
        if self.expose_scans:
            midpoint = first + .5*self.period*(BEAMS-1)/BEAMS
            self.pending_scans.append((first + max(self.latency, self.period),
                                       midpoint, ranges[0].astype(float)*.001))
        line=" ".join(f"{n*.001:.3f}" for n in ranges[0])
        self.process.stdin.write(f"{first:.8f} {line}\n")
        self.process.stdin.flush()
        if not self.index:
            return
        if not select.select([self.process.stdout],[],[],8.)[0]:
            raise TimeoutError("Board RF2O scan matcher failed to return a scan result")
        result=np.fromstring(self.process.stdout.readline(),sep=" ")
        if result.shape!=(9,) or not np.isfinite(result).all() or abs(result[0]-first)>2e-8:
            raise RuntimeError("Board RF2O scan matcher returned malformed or mismatched output")
        if result[2]:
            self.pending.append((first+self.latency,result[1],result[3:5].copy(),
                                 float(result[5]),result[6:9].copy()))

    def _advance(self,t):
        fresh=None
        while self.pending_scans and self.pending_scans[0][0] <= t + 1e-10:
            _, midpoint, ranges = self.pending_scans.popleft()
            self.last_scan = (midpoint, ranges)
        while self.pending and self.pending[0][0]<=t+1e-10:
            self.last_receipt_s,self.last_source_s,xy,yaw,self.twist=self.pending.popleft()
            self.current=(xy,yaw)
            fresh=(xy.copy(),yaw)
        return fresh

    def step(self,t,state):
        """Return a newly received (local_xy_m, relative_yaw_rad) once, else None."""
        if self.process is None: raise RuntimeError("The scan matcher is closed")
        if self.frames and t<=self.frames[-1][0]: raise ValueError("Increasing physics timestamps required")
        if self.start is None: self.start=t
        q=np.asarray(state["quaternion"])[[1,2,3,0]]
        self.frames.append((t,np.asarray(state["position"],dtype=float).copy(),q))
        first=self.start+self.index*self.period
        while first+self.period*(BEAMS-1)/BEAMS<=t:
            self._scan(first)
            self.index+=1
            first=self.start+self.index*self.period

            while len(self.frames)>1 and self.frames[1][0]<=first:
                self.frames.popleft()
        return self._advance(t)

    def read(self,t):
        """Return latest received (xy,yaw) while younger than 0.55 s, else None."""
        self._advance(t)
        if self.current is None or not 0<=t-self.last_receipt_s<=.55: return None
        xy,yaw=self.current
        return xy.copy(),yaw

    def close(self):
        if self.process is not None:
            p,self.process=self.process,None
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                p.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                p.terminate()
                try: p.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            finally:
                p.stdout.close()
        self.logs.cleanup()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
