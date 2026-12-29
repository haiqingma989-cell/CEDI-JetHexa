import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch as t

import gate
import gpat
import policies as pl
from reward import reward_for_episode

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
WEIGHTS = BASE / "weights"
seed = 12162026
init_seed = 23122026


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def initialize():
    old = archive(WEIGHTS / "initializer.npz")
    x = archive(DATA / "calibration.npz")["x"]
    assert len(x) == 11035
    np.testing.assert_allclose(gpat.predict_margin(x, .6), .08 * x[:, 46], atol=1e-10)
    z = np.clip((x - old["center"]) / old["scale"], -7., 7.)
    for k in ("0", "1"):
        z = np.tanh(z @ old["start_w" + k] + old["start_b" + k])
    actor = (z @ old["start_w2"] + old["start_b2"]).mean(0)
    value = (z @ old["start_vw"] + old["start_vb"]).mean()
    init = gpat.init(init_seed, actor, value)
    initial = archive(WEIGHTS / "batch00.npz")
    for key, tensor in init.items():
        np.testing.assert_allclose(initial[key], tensor, rtol=0, atol=1e-11)
    return old["center"], old["scale"], init


def read_episode(idx, corpus, terminal, reward_config, policy):
    lo, hi = corpus["start"][idx:idx + 2]
    n0, n1 = corpus["trace_start"][idx:idx + 2]
    x, a, rew = [corpus[key][lo:hi] for key in ("x", "a", "reward")]
    info = terminal[idx]
    ticks = 150 + 10 * np.arange(len(a))
    np.testing.assert_allclose(info["decision_times_s"], .02 * ticks, atol=1e-8, rtol=0)
    p, v, _ = policy.forward(x, ticks)
    rng = np.random.default_rng([seed, idx, 31])
    c = np.cumsum(p, axis=1)
    pred = np.sum(rng.random((len(a), 1)) >= c / c[:, [-1]], axis=1)
    np.testing.assert_array_equal(a, pred)
    logp = np.log(p[np.arange(len(a)), a])
    np.testing.assert_allclose(logp, corpus["logp"][lo:hi], atol=1e-7, rtol=0)
    np.testing.assert_allclose(v, corpus["values"][lo:hi], atol=1e-7, rtol=0)
    check, score = reward_for_episode(info, corpus["trace"][n0:n1], info["decision_times_s"], reward_config)
    np.testing.assert_allclose(check, rew, atol=1e-7, rtol=0)
    target = np.empty(len(v))
    nxt = gae = 0.
    for m in reversed(range(len(a))):
        gae = rew[m] + nxt - v[m] + .95 * gae
        target[m] = v[m] + gae
        nxt = v[m]
    prior = gate.gated_offset(x, pl, policy.w, True)
    gap = np.abs(np.log(p[:, 0]) - np.log(np.max(p[:, 1:], axis=1)))
    j = int(gap.argmin())
    assert j == corpus["anchor"][idx]
    bounds = corpus["branch_start"][5 * idx:5 * idx + 6]
    returns = [corpus["branch_reward"][s:e].sum() for s, e in zip(bounds, bounds[1:])]
    np.testing.assert_allclose(returns[a[j]], rew[j:].sum(), atol=1e-8, rtol=0)
    aux = dict(idx=idx, j=j, observed=int(a[j]), returns=returns)
    return (x, a, logp, target - v, target, ticks, score["return_score"], idx, prior), aux


def fit(data, j, step, aux):
    x, a, lp, adv, tar, ticks = [np.concatenate(tup) for tup in list(zip(*data))[:6]]
    adv = (adv - adv.mean()) / (adv.std() + 1e-08)
    pr = np.random.default_rng([seed, j, 41])
    inputs = [t.tensor(m) for m in gpat.features(x, ticks, center, scale)]
    offset = t.tensor(np.concatenate([s[8] for s in data]))
    anchors = np.cumsum([0] + [len(q[1]) for q in data[:-1]]) + np.array([r['j'] for r in aux])
    assert np.array_equal(a[anchors], [r['observed'] for r in aux])
    paired = [item[anchors] for item in inputs]
    scores = t.tensor([r['returns'] for r in aux])
    gains = (scores[:, :1] - scores[:, 1:]) / 100.0

    def relative_loss():
        logits, _, _ = gpat.network(W, paired, t)
        dynamic = logits - W['bias']
        return (dynamic[:, :1] - dynamic[:, 1:] - gains).square().mean()
    before = relative_loss().item()

    def f(ids):
        z, v, _ = gpat.network(W, [item[ids] for item in inputs], t)
        return (t.log_softmax(z + offset[ids], -1), v)
    ids = t.arange(len(x))
    with t.no_grad():
        l, val = f(ids)
        np.testing.assert_allclose(l[ids, a].numpy(), lp, atol=1e-09, rtol=0.0)
        np.testing.assert_allclose(val.numpy(), tar - np.concatenate([q[3] for q in data]), atol=1e-08, rtol=0.0)
    for ep in range(6):
        order = pr.permutation(len(x))
        for i in range(0, len(x), 64):
            idx = order[i:i + 64]
            opt.zero_grad(set_to_none=True)
            l, v = f(idx)
            rho = t.exp(l[t.arange(len(idx)), a[idx]] - t.tensor(lp[idx]))
            ga = t.tensor(adv[idx])
            J = t.minimum(rho * ga, rho.clamp(0.8, 1.2) * ga).mean()
            ent = -(l.exp() * l).sum(1).mean()
            loss = -J + 0.5 * t.nn.functional.smooth_l1_loss(v, t.tensor(tar[idx])) - 0.01 * ent + 0.5 * relative_loss()
            loss.backward()
            t.nn.utils.clip_grad_norm_(list(W.values()), 0.5, error_if_nonfinite=True)
            step += 1
            opt.step()
        with t.no_grad():
            d = f(ids)[0][ids, a].numpy() - lp
            kl = float(np.mean(np.expm1(d) - d))
        if kl > 0.02:
            break
    return (step, ep + 1, kl, len(x), before, relative_loss().item())


def snapshot(folder, num):
    path = folder / f"batch{num:02d}.npz"
    params = {k: v.detach().numpy() for k, v in W.items()}
    np.savez(path, center=center, scale=scale, **params)
    return path


def main():
    global center, scale, W, opt
    if not __debug__:
        raise RuntimeError("Replay requires validation. Run without -O.")
    parser = argparse.ArgumentParser(description="Replay the original 40 PPO updates from logged on-policy batches.")
    parser.add_argument("--output", type=Path, default=BASE.parent / "work/ppo")
    parser.add_argument("--batches", type=int, choices=range(1, 41), default=40, metavar="1..40")
    args = parser.parse_args()
    folder = args.output.resolve()
    if folder in (WEIGHTS, DATA, BASE):
        parser.error("Choose a separate output directory")
    folder.mkdir(exist_ok=True, parents=True)
    t.set_num_threads(2)
    t.set_default_dtype(t.float64)
    t.use_deterministic_algorithms(True)
    center, scale, initial = initialize()
    W = {k: t.tensor(v, requires_grad=True) for k, v in initial.items()}
    opt = t.optim.Adam(list(W.values()), lr=3e-4, foreach=False)
    corpus = archive(DATA / "ppo_rollouts.npz")
    terminal = json.loads((DATA / "terminal.json").read_text(encoding="utf8"))
    cfg = json.loads((DATA / "reward.json").read_text(encoding="utf8"))
    folds = [archive(WEIGHTS / f"fold{k}.npz") for k in range(5)]
    np.testing.assert_array_equal(corpus["calibration_fold"], np.random.default_rng(1218).permutation(480) % 5)
    with (DATA / "training_history.csv").open(encoding="utf8") as file:
        reference = list(csv.DictReader(file))
    ck = snapshot(folder, 0)
    step = 0
    history = []
    for j in range(args.batches):
        episodes, aux = [], []
        for idx in range(12 * j, 12 * j + 12):
            policy = gate.GateActor(ck, pl, folds[corpus["calibration_fold"][idx]], True)
            row, pair = read_episode(idx, corpus, terminal, cfg, policy)
            episodes.append(row)
            aux.append(pair)
        step, epochs, kl, n, loss0, loss1 = fit(episodes, j, step, aux)
        ck = snapshot(folder, j + 1)
        report = dict(batch=j + 1, steps=step, epochs=epochs, kl=kl, n=n, aux_before=loss0,
                      aux_after=loss1, training_return=float(np.mean([item[6] for item in episodes])))
        for key, value in report.items():
            np.testing.assert_allclose(value, float(reference[j][key]), atol=1e-7, rtol=0)
        history.append(report)
        print(f"Batch {j + 1:2d}, steps {step:4d}, return {report['training_return']:.3f}, KL {kl:.6f}", flush=True)
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf8")
    if args.batches == 40:
        actual = archive(ck)
        expected = archive(WEIGHTS / "batch40.npz")
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-7)
        err = max(float(np.max(np.abs(actual[k] - expected[k]))) for k in expected)
        print(f"Final checkpoint verified. Maximum absolute parameter error {err:.3g}")


if __name__ == "__main__":
    main()
