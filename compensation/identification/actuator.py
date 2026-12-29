"""Effective actuator model used exclusively on the Gazebo side of the command interface."""
import json
from pathlib import Path
import numpy as np


DEFAULT = dict(stroke=1., side=0., middle=1., trim=0., lift=1., middle_height=0.)


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    params = data.get("actuator", data)
    if set(params) != set(DEFAULT) or not np.isfinite(list(params.values())).all():
        raise ValueError("Incomplete or nonfinite actuator specification")
    return params


class CalibratedClient:
    """Map commanded radian targets to effective servo set points before PD integration."""
    def __init__(self, client, neutral, lower, upper, params):
        self.client = client
        self.neutral = np.asarray(neutral)
        self.lower, self.upper = lower, upper
        self.scale = np.ones(18)
        self.offset = np.zeros(18)
        self.scale[::3] = params["stroke"]*(1+params["side"]*np.array([-1,-1,-1,1,1,1]))
        self.scale[[3,12]] *= params["middle"]
        self.scale[1::3] = self.scale[2::3] = params["lift"]
        self.offset[::3] = params["trim"]
        self.offset[[4,13]] = params["middle_height"]

    def actual(self, q):
        return np.clip(self.neutral+(np.asarray(q)-self.neutral)*self.scale+self.offset,self.lower,self.upper)

    def reset(self, q, *args, **kwargs):
        return self.client.reset(self.actual(q),*args,**kwargs)

    def step(self, q, *args, **kwargs):
        return self.client.step(self.actual(q),*args,**kwargs)
