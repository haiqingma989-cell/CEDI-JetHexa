from collections import deque
LIMIT = 45.0
NO_PROGRESS = 4.8
MIN_PROGRESS = 0.02
SAFETY = 0.03
EMERGENCY = 0.015
RECOVERY = 0.96
PREVIEW = 0.28
TIME_COST = 0.2
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / 'data/geometry.json'
CONFIG = json.loads(GEOMETRY.read_text(encoding='utf-8'))
DECK = CONFIG['geometry']
FEET = np.asarray(CONFIG['reference_neutral_centres_xyz'])[:, :2]
SIDES = np.array([1, 1, 1, -1, -1, -1])
LEGS = ('LF', 'LM', 'LR')
RETAINED = (0.8, 0.6, 0.4, 0.2)
DT = 0.2

def margin(x, y, h):
    c, s = (np.cos(h)[..., None], np.sin(h)[..., None])
    fy = np.asarray(y)[..., None] + s * FEET[:, 0] + c * FEET[:, 1]
    fx = np.asarray(x)[..., None] + c * FEET[:, 0] - s * FEET[:, 1]
    side = DECK['rail_width_m'] / 2 - abs(fy - SIDES * DECK['rail_center_m'])
    ends = np.minimum(fx - DECK['xmin_m'], DECK['xmax_m'] - fx)
    return np.minimum(side, ends).min(axis=-1) - DECK['foot_radius_m']

def row(p, leg, sev, age, x, y, h, vx, vy, w):
    m = margin(x, y, h)
    ahead = margin(x + 0.6 * vx, y + 0.6 * vy, h + 0.6 * w)
    return np.concatenate((np.stack((p, age / 8, y / 0.1, h / 0.3, vx / 0.08, vy / 0.04, w / 0.15, m / 0.08, (ahead - m) / 0.03), axis=-1), leg, sev), axis=-1)

def history_row(now, prev, smooth):
    return np.concatenate((now, smooth, now[..., :1] - prev[..., :1], (now[..., 9:12] * prev[..., 9:12]).sum(-1, keepdims=True), (now[..., 12:] * prev[..., 12:]).sum(-1, keepdims=True)), axis=-1)

def projected(obs):
    return float(min(margin(obs.x, obs.y, obs.heading), margin(obs.x + PREVIEW * obs.vx, obs.y + PREVIEW * obs.vy, obs.heading + PREVIEW * obs.rate))) if np.isfinite([obs.x, obs.y, obs.heading, obs.vx, obs.vy, obs.rate]).all() else -1.0

def must_brake(m, mode, since_request):
    return not np.isfinite(m) or m <= EMERGENCY or (m <= SAFETY and (mode == 'fixed' or since_request is None or since_request >= RECOVERY))

class Progress:

    def __init__(self):
        self.window = deque(maxlen=round(NO_PROGRESS / 0.2) + 1)

    def stalled(self, distance):
        self.window.append(distance)
        return len(self.window) == self.window.maxlen and self.window[0] - distance < MIN_PROGRESS
