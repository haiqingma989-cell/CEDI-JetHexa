import numpy as np
import json
from pathlib import Path
geom = json.loads((Path(__file__).resolve().parent / 'data/geometry.json').read_text(encoding='utf-8-sig'))
feet = np.asarray(geom['reference_neutral_centres_xyz'])[:, :2]
deckside = np.array([1, 1, 1, -1, -1, -1]) * geom['geometry']['rail_center_m']

def predict_margin(x, d):

    def lateral(h):
        y = (x[:, 2] * 0.1 + x[:, 5] * 0.04 * h)[:, None]
        yaw = (x[:, 3] * 0.3 + x[:, 6] * 0.15 * h)[:, None]
        return np.abs(y + np.sin(yaw) * feet[:, 0] + np.cos(yaw) * feet[:, 1] - deckside).max(axis=1)
    return 0.08 * x[:, 7] + lateral(0.0) - lateral(d)
GROUPS = [[2, 3, 4, 5, 6], [18, 19, 20, 21, 22], [0, 1, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31, 32, 33, 34, 35, 39, 40, 41], *[[9 + i, 25 + i, 36 + i, 42 + i] for i in range(3)], [7, 8, 23, 24, 45, 46]]
MASK = np.zeros((7, 47))
for k, ix in enumerate(GROUPS):
    MASK[k, ix] = 1.0
assert np.all(MASK.sum(0) == 1)
D = 32
H = 4
F = 64
EPS = 1e-05

def timing(ticks):
    ticks = np.asarray(ticks, dtype=np.int64)
    now = (ticks + 13) // 12 * 12
    later = (ticks + 10 + 13) // 12 * 12
    return ((now - ticks) * 0.02, (later - ticks) * 0.02, (later - now) * 0.02)

def features(x, ticks, center, scale):
    x = np.asarray(x, dtype=np.float64)
    ticks = np.asarray(ticks, dtype=np.int64)
    assert x.shape == (len(ticks), 47)
    u = np.clip((x - center) / scale, -7.0, 7.0)
    d, e, g = timing(ticks)
    phi = 2 * np.pi * (ticks % 48) / 48.0
    m = lambda h: np.clip((predict_margin(x, h) - 0.03) / 0.04, -3, 3)
    m0, m1, mb = (m(d), m(e), m(0.04))
    phase = np.column_stack([np.sin(phi), np.cos(phi), d / 0.24, e / 0.48, g / 0.24, m0, m1, mb])
    p = x[:, 36:39]
    sortedp = np.sort(p, axis=1)
    gap = sortedp[:, 2] - sortedp[:, 1]
    wait = np.column_stack([x[:, 35], 1 - gap, x[:, 40], e / 0.48, g / 0.24, m1, m1 - m0, x[:, 8]])
    routes = [np.column_stack([p[:, i], x[:, 42 + i], x[:, 25 + i], d / 0.24, g / 0.24, m0, m1 - m0, x[:, 8]]) for i in range(3)]
    abort = np.column_stack([x[:, 35], 1 - gap, x[:, 45], np.full(len(x), 0.04 / 0.24), x[:, 7], mb, m1 - mb, x[:, 8]])
    query = np.stack([wait, *routes, abort], axis=1)
    return (u[:, None, :] * MASK[None], phase, query)

def init(seed, actor_mean, value_mean):
    rng = np.random.default_rng(seed)
    w = {}

    def rand(k, n, m, sd=None):
        w[k] = rng.normal(0, sd or np.sqrt(2.0 / (n + m)), (n, m))
    rand('token', 47, D)
    rand('types', 8, D, 0.25)
    rand('phase', 8, D)
    rand('action', 5, D, 0.4)
    rand('dynamic', 8, D)
    for label in ['enc', 'dec']:
        for name in ['Q', 'K', 'V', 'O']:
            rand(label + name, D, D)
        rand(label + 'in', D, F)
        rand(label + 'out', F, D)
        w[label + 'b1'] = np.zeros(F)
        w[label + 'b2'] = np.zeros(D)
        for k in ['1', '2']:
            w[label + 'g' + k] = np.ones(D)
            w[label + 's' + k] = np.zeros(D)
    w['readout'] = rng.normal(0, 0.001, D)
    w['bias'] = np.asarray(actor_mean).copy()
    w['critic'] = rng.normal(0, 0.003, D)
    w['vc'] = np.atleast_1d(value_mean).copy()
    return w

def network(w, inputs, torch=None):
    tok, phase, query = inputs
    n = len(tok)
    tanh = np.tanh if torch is None else torch.tanh
    cat = lambda xs: np.concatenate(xs, axis=1) if torch is None else torch.cat(xs, dim=1)

    def norm(z, k):
        if torch is not None:
            return torch.nn.functional.layer_norm(z, (D,), w[k[:3] + 'g' + k[3]], w[k[:3] + 's' + k[3]], EPS)
        z = z - z.mean(-1, keepdims=True)
        return z / np.sqrt(np.mean(z * z, -1, keepdims=True) + EPS) * w[k[:3] + 'g' + k[3]] + w[k[:3] + 's' + k[3]]

    def heads(x):
        z = x.reshape(n, -1, H, D // H)
        return z.swapaxes(1, 2)

    def block(q, kv, k):
        Q = heads(q @ w[k + 'Q'])
        K = heads(kv @ w[k + 'K'])
        V = heads(kv @ w[k + 'V'])
        att = Q @ K.swapaxes(-1, -2) / np.sqrt(D // H)
        att = softmax(att) if torch is None else torch.softmax(att, -1)
        h = norm(q + (att @ V).swapaxes(1, 2).reshape(n, -1, D) @ w[k + 'O'], k + '1')
        z = norm(h + tanh(h @ w[k + 'in'] + w[k + 'b1']) @ w[k + 'out'] + w[k + 'b2'], k + '2')
        return (z, att)
    a = cat([tanh(tok @ w['token']), tanh(phase @ w['phase'])[:, None]]) + w['types']
    mem, _ = block(a, a, 'enc')
    q = w['action'] + tanh(query @ w['dynamic'])
    h, att = block(q, mem, 'dec')
    logits = h @ w['readout'] + w['bias']
    v = h.mean(1) @ w['critic'] + w['vc']
    return (logits, v, att)

def softmax(z):
    a = np.exp(z - z.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)

def offset(x, pl, w, deploy):
    if not deploy:
        return pl.prior(x)
    u = np.clip((x[:, w['idx']] - w['mean_cal']) / w['sd_cal'], -5, 5)
    q = softmax(np.mean([pl.forward(u, w, 'Z%d_' % i) for i in pl.SEEDS], axis=0) / float(w['temperature']))
    y = x.copy()
    mix = pl.pool_weight(y, float(w['blend']))
    y[:, 35:39] = mix * q + (1.0 - mix) * x[:, 35:39]
    return pl.prior(y)

class GPATActor:

    def __init__(self, path, pl, w, deploy):
        with np.load(path, allow_pickle=False) as z:
            self.W = dict(z)
        self.center = self.W.pop('center')
        self.scale = self.W.pop('scale')
        self.deploy = deploy
        self.pl = pl
        self.w = w
        self.reset()

    def reset(self):
        self.j = 0

    def forward(self, x, ticks=None):
        if ticks is None:
            ticks = 150 + 10 * np.arange(len(x))
        logits, v, att = network(self.W, features(x, ticks, self.center, self.scale))
        return (softmax(logits + offset(x, self.pl, self.w, self.deploy)), v, att)

    def act(self, row, rng=None):
        p, v, _ = self.forward(row[None], np.array([150 + 10 * self.j]))
        self.j += 1
        a = int(p[0].argmax() if rng is None else rng.choice(5, p=p[0]))
        return (a, float(np.log(p[0, a])), float(v[0]))
