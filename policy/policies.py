from pathlib import Path
import numpy as np
B = Path(__file__).resolve().parent
PRIMARY = ('Bayes', 'VoI', 'DDQN', 'CEDI')
SEEDS = (311, 463, 787)
VARIANTS = tuple(('DDQN%d' % i for i in SEEDS))
EDGES = np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85])
NS = 1 + 6 * len(EDGES)

def symbol(x):
    p = x[:, 36:39]
    m = p.max(axis=1)
    k = np.searchsorted(EDGES, m, side='right')
    return np.where(k == 0, 0, 1 + (k - 1) * 6 + 3 * (m < x[:, 35]) + p.argmax(axis=1))

def predict_belief(b, h):
    q = b.copy()
    q[..., 1:] += h * b[..., :1] / 3
    q[..., 0] *= 1 - h
    return q

def update(b, obs, w):
    q = predict_belief(b, w['hazard'])
    q = q * w['tempered'][obs]
    return q / q.sum(axis=-1, keepdims=True)

def beliefs(x, w):
    b = np.array([1.0, 0.0, 0.0, 0.0])
    obs = symbol(x)
    result = []
    for k in obs:
        b = update(b, k, w)
        result.append(b)
    return (np.array(result), obs)

def prior(x):
    p = np.clip(x[:, 36:39], 1e-05, 1 - 1e-05)
    return np.column_stack([np.zeros(len(x)), np.clip(2.2 * (np.log(p / (1 - p)) - np.log(1.5)), -9, 6), np.clip((0.045 - x[:, 46] * 0.08) / 0.006, -2, 6)])

def bayes(x, b):
    m = np.minimum(x[:, 7], x[:, 46]) * 8
    urgency = np.clip((5.0 - m) / 2.0, 0, 1)
    limit = 1.0 - (2.0 + 38.0 * urgency) / 132.0
    k = b[:, 1:].argmax(1) + 1
    lead = b[:, 1:].max(1)
    return np.where((m <= 1.5) & (lead < limit), 4, np.where(lead >= limit, k, 0))

def voi(x, b, obs, w, detail=False):
    uc, ui = w['payoff']
    m = np.minimum(x[:, 7], x[:, 46]) * 8
    loss_stop = -72.0 * np.clip((m - 3.0) / 4.0, 0.0, 1.0)
    risk = np.searchsorted(w['errors'], 3.0 - m, side='right') / len(w['errors'])
    rewards = ui + (uc - ui) * b[:, 1:]
    choices = np.column_stack([rewards, loss_stop])
    choose = choices.argmax(axis=1) + 1
    q = predict_belief(b, w['hazard'])[:, None, :] * w['observe'][obs]
    best = ui * q.sum(2) + (uc - ui) * q.max(2)
    lookahead = np.maximum(best, loss_stop[:, None] * q.sum(2)).sum(1)
    wait = (1.0 - risk) * lookahead - 0.2 * (0.2 + 1.0 - b[:, 0])
    result = np.where(wait > choices.max(1), 0, choose)
    if detail:
        return (result, choices, wait, risk)
    return result

def forward(z, w, name):
    hidden = np.tanh(z @ w[name + '0'] + w[name + '1'])
    second = np.tanh(hidden @ w[name + '2'] + w[name + '3'])
    return second @ w[name + '4'] + w[name + '5']

def ddqn(x, w):
    xx = np.clip((x - w['center']) / w['scale'], -7, 7)
    return np.stack([forward(xx, w, 'Q%d_' % seed) for seed in SEEDS]) + float(w['prior_weight']) * prior(x)

def pool_weight(x, base):
    urgency = np.clip((5.0 - 8.0 * np.minimum(x[:, 46], x[:, 7])) / 2.0, 0.0, 1.0)
    return (base + (0.7 - base) * urgency)[:, None]

def load_weights():
    with np.load(B / 'weights/frozen.npz', allow_pickle=False) as f:
        return dict(f)

class Actor:

    def __init__(self, tag, w):
        self.tag = tag
        self.w = w
        self.b = np.array([1.0, 0.0, 0.0, 0.0])

    def act(self, row, rng=None):
        assert rng is None
        x = row[None, :]
        w = self.w
        if self.tag in ('Bayes', 'VoI'):
            o = symbol(x)
            self.b = update(self.b, o[0], w)
            a = bayes(x, self.b[None, :]) if self.tag == 'Bayes' else voi(x, self.b[None, :], o, w)
        elif self.tag in VARIANTS + ('DDQN',):
            q = ddqn(x, w)
            a = (q.mean(0) if self.tag == 'DDQN' else q[VARIANTS.index(self.tag)]).argmax(1)
        else:
            raise ValueError(self.tag)
        return (int(a[0]), 0.0, 0.0)
