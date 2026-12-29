import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from preprocess import LEGS
from readout import read_params, readout_estimates, reference, views
from runtime import DEFAULT_WEIGHTS, FOLDS, cross_fitted

HERE = Path(__file__).resolve().parent
TABLE_TIMES = (0.2, 0.6, 1.0, 1.2, 1.4, 2.0, 3.0, 5.0)


def replay(data, scores, weights):
    network = {}
    for fold in FOLDS:
        with np.load(weights / f"fold_model_{fold}.npz", allow_pickle=False) as parameters:
            network[fold] = read_params(parameters), parameters["affine"]
    rows = data["rows"]
    times = data["ticks"].astype(float).round(4)
    ref = reference(rows)
    faults = np.asarray(LEGS)[data["leg"]]
    severity = np.rint(100 * (1 - data["scale"])).astype(int)
    for epoch in np.arange(1, 26) / 5.0:
        steps = np.searchsorted(times, data["onset"] + epoch, side="right") - 1
        if not np.all(steps == steps[0]):
            raise ValueError("Expected all 480 walks on the same relative decision grid")
        step = steps[0]
        end = 75 + 5 * step
        elapsed = times[step] - data["onset"]
        predleg = scores["p_leg"][:, step].argmax(1)
        alarm = scores["p_fault"][:, step] >= 0.5
        identified = alarm & (predleg == data["leg"])
        original = np.clip(scores["retained_pct"][:, step].astype(float) / 100, .2, .8)
        features = views(rows[:, end - 48:end], rows[:, 27:75], np.full(len(rows), end), ref)
        refined = readout_estimates(features, predleg, data["fold"], original, network)
        estimate = scores["age"][:, step]
        predicted = 100 * (1 - refined)
        error = np.abs(predicted - severity)
        yield dict(id=data["ids"], fold=data["fold"], split=data["split"],
                   epoch_s=np.full(len(rows), epoch), cutoff_s=np.full(len(rows), times[step]),
                   true_s=elapsed, estimated_s=estimate, signed_s=estimate - elapsed,
                   leg=faults, leading_leg=np.asarray(LEGS)[predleg], detected=alarm,
                   identified=identified, severity_pct=severity, predicted_pct=predicted,
                   tcn_pct=100 * (1 - original), sensor_ok=data["valid"][:, step],
                   error_pp=error, joint_hit=identified & (error <= 10.00001))


def summarize(frame):
    return {
        "epoch_s": float(frame["epoch_s"][0]),
        "n": len(frame["id"]),
        "correct": int(frame["identified"].sum()),
        "accuracy_pct": float(100 * frame["identified"].mean()),
        "severity_mae_pp": float(frame["error_pp"].mean()),
        "duration_mae_s": float(np.abs(frame["signed_s"]).mean()),
        "fresh": int(frame["sensor_ok"].sum()),
    }


def verify(results):
    with (HERE / "reference.csv").open(encoding="utf8", newline="") as file:
        reference_rows = list(csv.DictReader(file))
    for col in ("epoch_s", "correct", "fresh", "severity_mae_pp", "duration_mae_s"):
        actual = [r[col] for r in results]
        expected = [float(r[col]) for r in reference_rows]
        atol = {"severity_mae_pp": 0.001, "duration_mae_s": 0.0001}.get(col, 0)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=col)
    print(f"Verified all {len(results)} time points against the archived results.")


def main():
    parser = argparse.ArgumentParser(description="Replay the 480 walks and compute the diagnostic accuracy table.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--readouts", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, help="Optional output folder for per-walk and summary CSV files")
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as features:
        data = dict(features)
    scores = cross_fitted(data, args.weights, check_causality=args.verify)
    frames = list(replay(data, scores, args.readouts))
    results = [summarize(frame) for frame in frames]
    print(" Time (s)   Correct    Accuracy   Severity MAE (pp)   Duration MAE (s)")
    for r in results:
        if r["epoch_s"] in TABLE_TIMES:
            accuracy = Decimal(100 * r["correct"]) / Decimal(r["n"])
            rounded = accuracy.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            print(f"{r['epoch_s']:9.1f}   {r['correct']:3d}/{r['n']}    {rounded:6.1f}%"
                  f"   {r['severity_mae_pp']:17.2f}   {r['duration_mae_s']:16.3f}")
    if args.verify:
        verify(results)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "summary.csv").open("w", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        with (args.out / "predictions.csv").open("w", encoding="utf8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(frames[0])
            for frame in frames:
                writer.writerows(zip(*frame.values()))


if __name__ == "__main__":
    main()
