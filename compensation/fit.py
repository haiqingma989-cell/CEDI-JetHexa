"""Replay the 40 residual-controller updates using recorded on-policy transitions."""
from pathlib import Path
import argparse
import numpy as np
from straight.curriculum_rl.ppo import PPO, SampledTrajectory

HERE = Path(__file__).resolve().parent
SEED = 6120626


class Residual(PPO):
    def adam(self, grads):
        initial = {k: v.copy() for k, v in self.p.items() if k.startswith("actor_")}
        super().adam(grads)
        for k, value in initial.items():
            self.p[k] = value + .20 * (self.p[k] - value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    agent = Residual(12, SEED)
    with np.load(HERE / "weights/warm_start.npz", allow_pickle=False) as initial:
        for name in initial.files:
            agent.p[name] = initial[name].copy()
    with np.load(HERE / "rollouts.npz", allow_pickle=False) as source:
        data = dict(source)
    cuts = data["offsets"]
    if len(cuts) != 481 or cuts[0] != 0 or cuts[-1] != 22354 or min(np.diff(cuts)) < 1:
        raise ValueError("Unexpected training episode offsets")
    for batch in range(40):
        episodes = []
        for i in range(12 * batch, 12 * (batch + 1)):
            tr = SampledTrajectory(agent, None)
            span = slice(cuts[i], cuts[i + 1])
            tr.x = data["low_obs"][span]
            tr.latent = data["low_z"][span]
            tr.lp = data["low_lp"][span]
            tr.values = data["low_values"][span]
            episodes.append((tr, data["low_rewards"][span]))
        agent.update(episodes, np.random.default_rng([SEED, batch, 42]))
    actor = {k: v for k, v in agent.p.items() if k.startswith("actor_")}
    with np.load(HERE / "weights/actor.npz", allow_pickle=False) as expected:
        for k, v in actor.items():
            np.testing.assert_allclose(v, expected[k], atol=1e-8, rtol=0)
        err = max(np.max(np.abs(v - expected[k])) for k, v in actor.items())
    print(f"40 updates, {len(cuts)-1} episodes, {cuts[-1]} transitions. Max actor error {err:.3g}")
    if args.output:
        dest = args.output.resolve()
        if (HERE / "weights") in dest.parents:
            parser.error("Choose an output outside the reference weights directory")
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest, **actor)


if __name__ == "__main__":
    main()
