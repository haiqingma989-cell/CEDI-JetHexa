"""On-policy PPO for bounded residual gait commands. Runtime only needs NumPy."""
import numpy as np


ACTION_DIM = 3
HIDDEN = 32
STD = 0.40
GAMMA = 0.985
GAE_LAMBDA = 0.95
CLIP = 0.20
TARGET_KL = 0.015


class PPO:
    def __init__(self, obs_dim, seed):
        self.p = {}
        rng = np.random.default_rng(seed)
        for net, outputs in (("actor", ACTION_DIM), ("value", 1)):
            self.p[net+"_w1"] = rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, HIDDEN))
            self.p[net+"_b1"] = np.zeros(HIDDEN)

            self.p[net+"_w2"] = np.zeros((HIDDEN, outputs))
            self.p[net+"_b2"] = np.zeros(outputs)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.steps = 0

    def forward(self, x, net):
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite policy observation")
        h = np.tanh(x @ self.p[net+"_w1"] + self.p[net+"_b1"])
        return h, h @ self.p[net+"_w2"] + self.p[net+"_b2"]

    def action(self, observation):
        """Deterministic inference, normalized residual before physics-side limits."""
        return np.tanh(self.forward(observation, "actor")[1])

    def gradients(self, x, h, dy, net):
        dh = (dy @ self.p[net+"_w2"].T) * (1 - h*h)
        return {net+"_w1": x.T @ dh, net+"_b1": dh.sum(axis=0),
                net+"_w2": h.T @ dy, net+"_b2": dy.sum(axis=0)}

    def adam(self, grads):
        norm = np.sqrt(sum((g*g).sum() for g in grads.values()))
        if not np.isfinite(norm):
            raise ValueError("Nonfinite gradient")
        scale = min(1., .5 / max(norm, 1e-12))
        self.steps += 1
        for key, grad in grads.items():
            grad = grad * scale
            self.m[key] = .9*self.m[key] + .1*grad
            self.v[key] = .999*self.v[key] + .001*grad*grad
            m = self.m[key] / (1-.9**self.steps)
            v = self.v[key] / (1-.999**self.steps)
            lr = .0003 if key.startswith("actor") else .001
            self.p[key] -= lr*m / (np.sqrt(v) + 1e-8)

    def update(self, episodes, rng):
        batches = [ep.batch(rewards) for ep, rewards in episodes if len(rewards)]
        if not batches:
            raise RuntimeError("No post-takeover transitions in this batch")
        x, latent, old_logp, adv, returns = [np.concatenate(v) for v in zip(*batches)]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for epoch in range(8):
            order = rng.permutation(len(x))
            for start in range(0, len(order), 64):
                idx = order[start:start+64]
                h, mean = self.forward(x[idx], "actor")
                delta = latent[idx] - mean
                log_ratio = logp(delta) - old_logp[idx]
                ratio = np.exp(np.clip(log_ratio, -50, 50))

                active = np.where(adv[idx] >= 0, ratio <= 1+CLIP, ratio >= 1-CLIP)
                dmean = -(adv[idx] * ratio * active)[:, None] * delta / (STD**2 * len(idx))
                grads = self.gradients(x[idx], h, dmean, "actor")
                vh, value = self.forward(x[idx], "value")
                dvalue = np.clip(value - returns[idx, None], -1., 1.) / len(idx)
                grads.update(self.gradients(x[idx], vh, dvalue, "value"))
                self.adam(grads)
            difference = logp(latent - self.forward(x, "actor")[1]) - old_logp
            kl = float(np.mean(np.expm1(np.clip(difference, -50, 50)) - difference))
            if kl >= TARGET_KL:
                break
        return dict(transitions=len(x), epochs=epoch+1, approx_kl=kl,
                    clip_fraction=float((np.abs(np.expm1(np.clip(difference, -50, 50))) > CLIP).mean()))


def logp(delta):

    return -.5*np.sum((delta/STD)**2, axis=-1)


class SampledTrajectory:
    def __init__(self, model, rng):
        self.model, self.rng = model, rng
        self.x, self.latent, self.lp, self.values = [], [], [], []

    def __call__(self, observation):
        x = np.asarray(observation, dtype=float)
        mean = self.model.forward(x, "actor")[1]
        delta = self.rng.normal(0, STD, ACTION_DIM)
        z = mean + delta
        self.x.append(x.copy())
        self.latent.append(z)
        self.lp.append(logp(delta))
        self.values.append(float(self.model.forward(x, "value")[1][0]))
        return np.tanh(z)

    def batch(self, rewards):
        rewards = np.asarray(rewards, dtype=float)
        if rewards.shape != (len(self.x),) or not np.isfinite(rewards).all():
            raise ValueError("One finite physical reward is required per sampled action")
        values = np.asarray(self.values)

        advantage = np.zeros(len(values))
        next_value = next_adv = 0.
        for i in reversed(range(len(values))):
            next_adv = rewards[i] + GAMMA*next_value - values[i] + GAMMA*GAE_LAMBDA*next_adv
            advantage[i], next_value = next_adv, values[i]
        return (np.asarray(self.x), np.asarray(self.latent), np.asarray(self.lp),
                advantage, advantage + values)
