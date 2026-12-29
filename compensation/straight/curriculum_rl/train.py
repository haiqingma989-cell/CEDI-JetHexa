"""Train a bounded residual PPO actor in a four-stage Gazebo severity curriculum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from straight.curriculum_rl.ppo import ACTION_DIM, PPO, SampledTrajectory


LEGS = ("LF", "LM", "LR")
LEVELS = (.8, .6, .4, .2)
OBS_DIM = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save(path, model, config, history):
    state = {prefix+k: a for prefix, arrays in (("p_", model.p), ("m_", model.m), ("v_", model.v))
             for k, a in arrays.items()}
    metadata = dict(config=config, history=history, adam_steps=model.steps)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, meta=json.dumps(metadata, allow_nan=False), **state)
    tmp.replace(path)


def load(path, model):
    with np.load(path, allow_pickle=False) as state:
        meta = json.loads(str(state["meta"]))
        for prefix, arrays in (("p_", model.p), ("m_", model.m), ("v_", model.v)):
            for k in arrays:
                a = state[prefix+k]
                if a.shape != arrays[k].shape or not np.isfinite(a).all():
                    raise ValueError("Invalid checkpoint array: " + k)
                arrays[k] = a.copy()
    model.steps = meta["adam_steps"]
    return meta


def training_cases(seed, update, stage, count, duration):
    rng = np.random.default_rng([seed, update, 1])
    jobs = []
    for i in range(count):
        leg_index = i % 3
        level_index = stage


        if stage and i // 3 % 2:
            level_index = (leg_index + update + i // 6) % stage
        retained = LEVELS[level_index]
        leg = LEGS[(leg_index + update) % 3]
        estimated = float(np.clip(retained + rng.normal(0, .045), .2, .8))
        case = dict(leg=leg, retained=retained, estimated_leg=leg, estimated_retained=estimated,
                    onset_s=float(rng.uniform(4.2, 6.2)), delay_s=float(rng.uniform(.8, 3.6)),
                    duration_s=duration)
        jobs.append((i, case, int(rng.integers(2**31))))
    return jobs


def train_group(port, inputs, model, jobs):
    from straight.curriculum_rl.rollout import World
    result = []
    with World(port, *inputs) as world:
        for index, case, sample_seed in jobs:
            trajectory = SampledTrajectory(model, np.random.default_rng(sample_seed))
            row = world.rollout(case, trajectory)
            r = np.asarray(row["rewards"], dtype=float)
            if r.shape != (len(trajectory.x),) or not np.isfinite(r).all():
                raise ValueError("Gazebo action/reward stream mismatch")
            info = {**row["info"], **case, "return": float(r.sum()), "transitions": len(r)}

            trajectory.model = trajectory.rng = None
            result.append((index, trajectory, r, info))
    return result


def eval_group(port, inputs, model, jobs):
    from straight.curriculum_rl.rollout import World
    rows = []
    with World(port, *inputs) as world:
        for i, case in jobs:
            reports = {}
            order = ("feedback", "ppo") if i%2 == 0 else ("ppo", "feedback")
            for name in order:
                act = model.action if name == "ppo" else lambda obs: np.zeros(ACTION_DIM)
                episode = world.rollout(case, act)
                reports[name] = {**episode["info"], "return": float(np.sum(episode["rewards"]))}
            rows.append((i, dict(case=case, order=order, **reports)))
    return rows


def collect(pool, fn, ports, inputs, model, jobs):
    tasks = [pool.submit(fn, port, inputs, model, jobs[i::len(ports)])
             for i, port in enumerate(ports) if i < len(jobs)]
    return sorted(row for task in tasks for row in task.result())


def train(args, ports, inputs):
    model = PPO(OBS_DIM, args.seed)
    checkpoint = args.output/"checkpoint.npz"
    config = dict(method="residual-ppo-gae-v1", retained_curriculum=LEVELS, seed=args.seed,
                  updates_per_stage=args.updates_per_stage, episodes_per_update=args.episodes_per_update,
                  duration=args.duration, input_sha256=[digest(p) for p in inputs],
                  source_sha256=[digest(HERE/n) for n in ("ppo.py", "rollout.py", "train.py")])
    config = json.loads(json.dumps(config))
    history = []
    if checkpoint.is_file():
        saved = load(checkpoint, model)
        if saved["config"] != config:
            raise ValueError("Checkpoint was produced by a different training configuration")
        history = saved["history"]
    with ProcessPoolExecutor(len(ports)) as pool:
        for u in range(len(history), len(LEVELS)*args.updates_per_stage):
            stage = u // args.updates_per_stage
            jobs = training_cases(args.seed, u, stage, args.episodes_per_update, args.duration)
            print(f"Collecting update {u+1}, current maximum loss {round(100*(1-LEVELS[stage]))}%", flush=True)
            rows = collect(pool, train_group, ports, inputs, model, jobs)
            stats = model.update([(trajectory, r) for _, trajectory, r, _ in rows],
                                 np.random.default_rng([args.seed, u, 2]))
            info = [row[-1] for row in rows]
            history.append(dict(update=u+1, stage=stage+1, current_retained=LEVELS[stage],
                                mean_return=float(np.mean([r["return"] for r in info])),
                                completed=sum(bool(r["completed"]) for r in info), episodes=info, **stats))
            save(checkpoint, model, config, history)
            print(f"Update {u+1} saved: {stats['transitions']} transitions, "
                  f"{history[-1]['completed']}/{len(info)} completed, mean return "
                  f"{history[-1]['mean_return']:.3f}", flush=True)
            write_json(args.output/"training.json", dict(config=config, updates=history))

    target = args.output/"actor.npz"
    tmp = target.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **{k: v for k, v in model.p.items() if k.startswith("actor_")})
    tmp.replace(target)


def evaluate(args, ports, inputs):
    model = PPO(OBS_DIM, args.seed)
    ckpt = args.output/"checkpoint.npz"
    saved = load(ckpt, model)
    if saved["config"]["input_sha256"] != [digest(p) for p in inputs]:
        raise ValueError("Evaluation environment differs from the checkpoint inputs")
    if len(saved["history"]) != 4*saved["config"]["updates_per_stage"]:
        raise ValueError("Curriculum unfinished; no final policy to evaluate")
    jobs = []
    for pct in args.eval_levels.split(","):
        severity = float(pct)/100.
        if not .20 <= severity <= .80:
            raise ValueError("Evaluation retained level must be 20–80 percent")
        for leg in LEGS:


            case = dict(leg=leg, retained=severity, estimated_leg=leg, estimated_retained=severity,
                        onset_s=5.30, delay_s=2.70, duration_s=20.)
            jobs.append((len(jobs), case))
    with ProcessPoolExecutor(len(ports)) as pool:
        rows = [r for _, r in collect(pool, eval_group, ports, inputs, model, jobs)]
    common = [r for r in rows if r["ppo"]["completed"] and r["feedback"]["completed"]]
    summary = {}
    for method in ("feedback", "ppo"):
        summary[method] = dict(completed=sum(bool(r[method]["completed"]) for r in rows),
                               mean_return=float(np.mean([r[method]["return"] for r in rows])))
        for k in ("terminal_y_cm", "terminal_yaw_deg", "forward_m"):
            summary[method]["paired_completed_mean_abs_"+k] = (
                float(np.mean([abs(r[method][k]) for r in common])) if common else None)
        summary[method]["paired_completed_mean_forward_m"] = (
            float(np.mean([r[method]["forward_m"] for r in common])) if common else None)
    report = dict(checkpoint_sha256=digest(ckpt), pairs=len(rows), common_completed=len(common),
                  routing="oracle leg and retained for both methods", summary=summary, rows=rows)
    write_json(args.output/"evaluation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k!="rows"}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate"))
    p.add_argument("--ports", required=True)
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--base-policy", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates-per-stage", type=int, default=4)
    p.add_argument("--episodes-per-update", type=int, default=6)
    p.add_argument("--duration", type=float, default=16.)
    p.add_argument("--seed", type=int, default=1203)
    p.add_argument("--eval-levels", default="70,50,30")
    args = p.parse_args()
    if args.episodes_per_update < 3 or args.updates_per_stage < 1 or not 11. <= args.duration <= 20.:
        p.error("Expected at least 3 episodes, 1 update per stage and 11–20 s walks")
    ports = [int(x) for x in args.ports.split(",")]
    if len(set(ports)) != len(ports) or any(not 1 <= n <= 65535 for n in ports):
        p.error("Invalid list of unique simulation ports")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = (args.urdf.resolve(), args.calibration.resolve(), args.base_policy.resolve())
    (train if args.mode == "train" else evaluate)(args, ports, inputs)


if __name__ == "__main__":
    main()
