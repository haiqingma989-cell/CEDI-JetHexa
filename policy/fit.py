import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import gpat
import policies as pl
from policies import SEEDS

B = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
with np.load(B / "data/calibration.npz", allow_pickle=False) as z:
    tr = dict(z)
with np.load(B / "weights/initializer.npz", allow_pickle=False) as z:
    normalizer = dict(z)
X, Y, EP, DD = [tr[k] for k in ("x", "truth", "ep", "done")]
K = 5
FOLD = np.random.default_rng(1218).permutation(480)[EP] % K


class InitialActor:
    def forward(self, x):
        net = normalizer
        z = np.clip((x - net["center"]) / net["scale"], -7, 7)
        for k in ("0", "1"):
            z = np.tanh(z @ net["end_w" + k] + net["end_b" + k])
        logits = z @ net["end_w2"] + net["end_b2"]
        return (gpat.softmax(logits + pl.prior(x)),)


def nll(p, y):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())

def fit_filter(mask):
    k = np.where(mask & ~DD)[0]
    oh = pl.symbol(X)
    hazard = ((Y[k] == 0) & (Y[k + 1] > 0)).sum() / (Y[k] == 0).sum()
    counts = np.full((pl.NS, 4), 0.5)
    np.add.at(counts, (oh[mask], Y[mask]), 1.0)
    likelihood = counts / counts.sum(0, keepdims=True)
    edge = np.zeros((pl.NS, pl.NS, 4))
    np.add.at(edge, (oh[k], oh[k + 1], Y[k + 1]), 1.0)
    obs = edge + 5.0 * likelihood[None, :, :]
    obs /= obs.sum(1, keepdims=True)
    np.testing.assert_allclose(obs.sum(1), 1.0)
    return dict(hazard=hazard, likelihood=likelihood, observe=obs)

def estimate_filter(w, summary):
    opts = np.array([0.25, 0.4, 0.55, 0.7, 0.85, 1.0])
    cv = np.zeros((len(opts), len(X), 4))
    o = pl.symbol(X)
    for j in range(K):
        f = fit_filter(FOLD != j)
        mask = FOLD == j
        idx = np.flatnonzero(mask)
        coef = f['likelihood'][None, :, :] ** opts[:, None, None]
        post = np.zeros((len(opts), 4))
        for i in idx:
            if i == 0 or DD[i - 1]:
                post[:] = np.array([1, 0, 0, 0])
            t = pl.predict_belief(post, f['hazard']) * coef[:, o[i], :]
            post = t / t.sum(1, keepdims=True)
            cv[:, i] = post
    loss = [nll(p, Y) for p in cv]
    opt = int(np.argmin(loss))
    w.update(fit_filter(np.ones(len(X), bool)))
    w['tempered'] = w['likelihood'] ** opts[opt]
    good = np.isin(tr['a'], [1, 2, 3]) & (tr['a'] == Y)
    bad = np.isin(tr['a'], [1, 2, 3]) & ~good
    w['payoff'] = np.array([tr['reward'][good].mean(), tr['reward'][bad].mean()])
    k = np.where(~DD)[0]
    x = X[k + 1]
    mnext = 8 * np.minimum(x[:, 7], x[:, 7] + 0.28 / 0.6 * (x[:, 46] - x[:, 7]))
    mnow = 8 * np.minimum(X[k, 7], X[k, 46])
    w['errors'] = np.sort(mnext - mnow)
    summary.update(temperature_exponent=float(opts[opt]), filter_cv_nll=dict(zip(map(str, opts), loss)), hazard=float(w['hazard']), payoff=w['payoff'].tolist())

def network(n, k):
    return nn.Sequential(nn.Linear(n, 48), nn.Tanh(), nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, k))

def store(w, net, name):
    for j, p in enumerate(net.parameters()):
        v = p.detach().numpy().astype(float)
        w[name + str(j)] = v.T if v.ndim == 2 else v

def fit_q(w, meta):
    template = normalizer
    w.update(center=template['center'], scale=template['scale'], prior_weight=0.12)
    x = torch.tensor(np.clip((X - w['center']) / w['scale'], -7, 7), dtype=torch.float32)
    a = torch.as_tensor(tr['a'], dtype=torch.long)
    rewards = torch.as_tensor(tr['reward'] / 100.0, dtype=torch.float32)
    u = torch.tensor(pl.prior(X) * w['prior_weight'], dtype=torch.float32)
    done = np.where(DD)[0]
    more = np.where(~DD)[0]
    logs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        gen = np.random.default_rng(seed)
        net = network(47, 5)
        target = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.001)
        seq = []
        for step in range(1, 3001):
            h = gen.choice(more, 192)
            k = torch.as_tensor(np.r_[h, gen.choice(done, 64)], dtype=torch.long)
            nxt = torch.as_tensor(h + 1, dtype=torch.long)
            with torch.no_grad():
                qnext = net(x[nxt]) + u[nxt]
                selected = qnext.argmax(1, keepdim=True)
                ref = rewards[k].clone()
                ref[:len(h)] += (target(x[nxt]) + u[nxt]).gather(1, selected).squeeze(1)
            q = net(x[k]) + u[k]
            pred = q.gather(1, a[k, None]).squeeze(1)
            td = F.smooth_l1_loss(pred, ref, beta=0.3)
            reg = (torch.logsumexp(q / 0.1, 1) * 0.1 - pred).mean()
            loss = td + 0.04 * reg
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                target.load_state_dict(net.state_dict())
                seq.append([step, float(td.detach()), float(reg.detach())])
        store(w, net, 'Q%d_' % seed)
        logs[str(seed)] = seq
        print('DDQN', seed, seq[-1], flush=True)
    meta['ddqn'] = {'recipe': 'Offline Double DQN, conservative regularizer 0.04 (temperature 0.1), fixed 0.12 times prior. 47-48-24-5 tanh, AdamW 0.0007. 192 nonterminal + 64 terminal per draw. Hard target every 100, gamma=1. Reward divided by 100. Last iterate. Primary is mean Q over three seeds.', 'training': logs}

def calnet(mask, idx, seed, epochs=35):
    xx = X[:, idx]
    mean = xx[mask].mean(0)
    sd = xx[mask].std(0).clip(0.025, None)
    inp = torch.tensor(np.clip((xx - mean) / sd, -5.0, 5.0), dtype=torch.float32)
    truth = torch.as_tensor(Y, dtype=torch.long)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = network(len(idx), 4)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.02)
    for epoch in range(epochs):
        for k in np.array_split(rng.permutation(np.where(mask)[0]), int(np.ceil(mask.sum() / 192))):
            z = inp[k]
            pred = net(z + 0.045 * torch.randn_like(z))
            loss = F.cross_entropy(pred, truth[k])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (net, mean, sd, net(inp[~mask]).detach().numpy())

def improve(w, meta):
    idx = np.array([i for i in range(47) if i not in (1, 7, 17, 23, 45, 46)])
    oo = np.zeros((len(X), 4))
    for f in range(K):
        for seed in SEEDS:
            _, _, _, p = calnet(FOLD != f, idx, seed)
            oo[FOLD == f] += p / len(SEEDS)
    tcn = X[:, 35:39]
    assert np.allclose(tcn.sum(1), 1.0)
    scores = []
    for temp in [0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.9, 2.2]:
        z = np.exp((oo - oo.max(1, keepdims=True)) / temp)
        z /= z.sum(1, keepdims=True)
        for mix in [1.0]:
            blended = mix * z + (1.0 - mix) * tcn
            scores.append((nll(blended, Y), mix, temp))
    nllmin, _, temp = min(scores)
    z = np.exp((oo - oo.max(1, keepdims=True)) / temp)
    z /= z.sum(1, keepdims=True)
    actor = InitialActor()
    residual = np.log(np.maximum(actor.forward(X)[0], 1e-20)) - pl.prior(X)
    quality = []
    for wt in [0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
        alpha = pl.pool_weight(X, wt)
        inp = X.copy()
        inp[:, 35:39] = alpha * z + (1 - alpha) * tcn
        a = (residual + pl.prior(inp)).argmax(1)
        j = np.flatnonzero(a)
        j = j[np.unique(EP[j], return_index=True)[1]]
        v = j[(a[j] == Y[j]) & (a[j] < 4)]
        hits = int(np.sum(np.abs(X[v, 41 + a[v]] - tr['alpha'][v]) <= 0.100000001))
        mistakes = int(len(j) - len(v))
        quality.append([hits - mistakes, -mistakes, -wt, hits, len(j)])
    meta['selection_grid'] = {'columns': ['hits_minus_errors', 'negative_errors', 'negative_base_mix', 'joint_hits', 'all_requests_or_aborts'], 'rows': quality}
    mix = -max(quality)[2]
    for seed in SEEDS:
        net, mean, sd, _ = calnet(np.ones(len(X), bool), idx, seed)
        store(w, net, 'Z%d_' % seed)
    w.update(idx=idx, mean_cal=mean, sd_cal=sd, temperature=temp, blend=mix)
    meta['new_candidate'] = dict(description='Recalibrate the diagnostic prior with three independent 41-48-24-4 MLPs on logged sensor vectors. PPO residual, brake prior and grade readout unchanged. Temperature by classifier log loss on 5 folds, weight by joint correct/grade minus false commitments on training prefixes with out-of-fold readouts. PPO itself has seen these training episodes. Increase weight up to 0.70 as predicted clearance drops from 5 to 3 cm.', blend=mix, temperature=temp, readout_cv_nll=nllmin, raw_nll=nll(tcn, Y), pooled_cv_nll=nll(pl.pool_weight(X, mix) * z + (1 - pl.pool_weight(X, mix)) * tcn, Y))
    print(meta['new_candidate'], flush=True)


def check_arrays(weights, name):
    with np.load(B / "weights" / name, allow_pickle=False) as expected:
        assert set(expected.files) == set(weights)
        err = max(float(np.max(np.abs(expected[k] - weights[k]))) for k in weights)
        print(f"{name} maximum absolute difference from released tensors {err:.6g}")


def refit_folds(weights, dest):
    oo = np.zeros((len(X), 4))
    assert len(np.unique(EP)) == 480
    for fold_id in range(K):
        mask = FOLD != fold_id
        assert len(np.unique(EP[mask])) == 384
        assert not set(EP[mask]).intersection(EP[~mask])
        w = {k: weights[k] for k in ("idx", "temperature", "blend")}
        for seed in SEEDS:
            net, mean, sd, p = calnet(mask, weights["idx"], seed)
            store(w, net, f"Z{seed}_")
            w.update(mean_cal=mean, sd_cal=sd)
            oo[~mask] += p / len(SEEDS)
        name = f"fold{fold_id}.npz"
        np.savez(dest / name, **w)
        check_arrays(w, name)
    return nll(gpat.softmax(oo / float(weights["temperature"])), Y)


def main():
    parser = argparse.ArgumentParser(description="Train baselines and fit deployment and cross-fitted offsets.")
    parser.add_argument("--output", type=Path, default=B.parent / "work/calibration")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest in (B, B / "weights", B / "data"):
        parser.error("Choose a separate output directory")
    dest.mkdir(parents=True, exist_ok=True)
    summary, weights = {}, {}
    estimate_filter(weights, summary)
    fit_q(weights, summary)
    improve(weights, summary)
    np.savez_compressed(dest / "frozen.npz", **weights)
    check_arrays(weights, "frozen.npz")
    summary["cross_fitted_nll"] = refit_folds(weights, dest)
    np.testing.assert_allclose(summary["cross_fitted_nll"], summary["new_candidate"]["readout_cv_nll"], atol=1e-8)
    (dest / "metrics.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
