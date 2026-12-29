import csv

import numpy as np

from infer import DATA, load_policy

ACTIONS = ("WAIT", "LF", "LM", "LR", "abort")


def first_event(policy, x, guard_s, gap_s):
    p = policy.forward(x)[0]
    a = p.argmax(axis=1)
    request = np.flatnonzero(a)
    j = int(request[0]) if len(request) else len(x)
    t_req = (15 + j) / 5 if j < len(x) else np.inf
    t = min(t_req, guard_s, gap_s)
    if not np.isfinite(t):
        return "censored", np.nan, np.nan
    if t == gap_s:
        return "gap", t, np.nan
    if t == guard_s:
        return "guard", t, np.nan
    k = int(a[j])
    return ACTIONS[k], t, x[j, 41 + k] if k in (1, 2, 3) else np.nan


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled.")
    actor = load_policy()
    with np.load(DATA / "hardware_replay.npz", allow_pickle=False) as z:
        frames, guards, gaps = z["x"], z["guard_s"], z["gap_s"]
    assert frames.shape == (480, 86, 47)
    with (DATA / "hardware_replay.csv").open(encoding="utf8") as f:
        labels = list(csv.DictReader(f))
    assert len(labels) == len(frames)
    result = {}
    for i, (x, guard, gap) in enumerate(zip(frames, guards, gaps)):
        action, t, estimate = first_event(actor, x, guard, gap)
        ref = labels[i]
        assert ref["id"] == f"trial_{i + 1:04d}" and ref["action"] == action
        np.testing.assert_allclose(t, float(ref["first_time"] or "nan"), atol=1e-8, rtol=0)
        alpha, onset = float(ref["alpha"]), float(ref["t_f"])
        correct = action == ref["leg"] and t >= onset
        assert correct == bool(int(ref["correct"]))
        row = result.setdefault(alpha, {"total": 0, "requests": 0, "lags": [], "mae": []})
        row["total"] += 1
        row["requests"] += int(action in ACTIONS[1:4])
        if correct:
            error = abs(estimate - alpha) * 100
            np.testing.assert_allclose([t - onset, error], [float(ref["lag"]), float(ref["abs_error_pp"])],
                                       atol=1e-8, rtol=0)
            row["lags"].append(t - onset)
            row["mae"].append(error)
    print("alpha  trials  requests  correct  mean lag (s)  severity MAE (pp)")
    for alpha, row in sorted(result.items()):
        print(f"{alpha:.1f}    {row['total']:4d}    {row['requests']:4d}     {len(row['lags']):4d}      "
              f"{np.mean(row['lags']):.4f}        {np.mean(row['mae']):.4f}")


if __name__ == "__main__":
    main()
