import argparse
import csv
from pathlib import Path

import numpy as np

import gate
import policies as pl

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
LABELS = ("continue", "compensate_LF", "compensate_LM", "compensate_LR", "abort")
WIDTHS = (2062, 2454, 2885)


def load_policy(checkpoint=BASE / "weights/batch40.npz"):
    return gate.GateActor(checkpoint, pl, pl.load_weights(), True)


def panel(width):
    with np.load(DATA / f"paired_{width}.npz", allow_pickle=False) as z:
        return dict(z)


def predict(method, x, actor):
    if method == "CEDI":
        return actor.forward(x)[0].argmax(axis=1)
    if method == "DDQN":
        return pl.ddqn(x, actor.w).mean(0).argmax(axis=1)
    beliefs, obs = pl.beliefs(x, actor.w)
    if method == "VoI":
        return pl.voi(x, beliefs, obs, actor.w)
    if method == "Bayes":
        return pl.bayes(x, beliefs)
    raise ValueError(method)


def verify(actor):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled.")
    results = {k: [] for k in pl.PRIMARY}
    with (DATA / "evaluation_cases.csv").open(encoding="utf8") as f:
        cases = {r["case_id"] for r in csv.DictReader(f)}
    assert len(cases) == 480
    count = 0
    for width in WIDTHS:
        rec = panel(width)
        seen = set()
        assert rec["start"][0] == 0 and rec["start"][-1] == len(rec["a"]) == len(rec["x"])
        for i, (lo, hi) in enumerate(zip(rec["start"], rec["start"][1:])):
            method, key = rec["method"][i], rec["case_id"][i]
            x, a = rec["x"][lo:hi], rec["a"][lo:hi]
            assert len(x) and not np.any(a[:-1]) and x.shape == (len(a), 47)
            np.testing.assert_array_equal(predict(method, x, actor), a, err_msg=f"{width} {key} {method}")
            assert (method, key) not in seen
            seen.add((method, key))
            results[method].append((rec["success"][i], rec["score"][i]))
            count += len(a)
        assert seen == {(m, k) for m in pl.PRIMARY for k in cases}
        print(f"{width / 100:.2f} cm  {len(seen)} episodes verified")
    print(f"{count} decisions verified")
    for name, values in results.items():
        n = sum(int(v[0]) for v in values)
        mean = np.mean([v[1] for v in values])
        print(f"{name:5s}  {n:4d}/{len(values)}   mean recorded return {mean:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Replay a stored CEDI history or verify every policy action.")
    parser.add_argument("--width", type=int, choices=WIDTHS, default=2454)
    parser.add_argument("--case", default="LF_20_38_00")
    parser.add_argument("--checkpoint", type=Path, default=BASE / "weights/batch40.npz")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    actor = load_policy(args.checkpoint)
    if args.verify:
        verify(actor)
        return
    data = panel(args.width)
    ids = np.flatnonzero((data["case_id"] == args.case) & (data["method"] == "CEDI"))
    if len(ids) != 1:
        parser.error("See data/evaluation_cases.csv for the available case IDs.")
    i = ids[0]
    start, end = data["start"][i:i + 2]
    x = data["x"][start:end]
    prob, value, attention = actor.forward(x)
    print("time_s  " + "  ".join(LABELS) + "  action")
    for j, p in enumerate(prob):
        print(f"{3 + 0.2 * j:.1f}  " + "  ".join(f"{v:.5f}" for v in p) + "  " + LABELS[int(p.argmax())])


if __name__ == "__main__":
    main()
