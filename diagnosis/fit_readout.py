import argparse
import csv
from pathlib import Path

import numpy as np

from readout import VIEWS, LEGS, combine, infer, reference, views
from runtime import DEFAULT_WEIGHTS, FOLDS, cross_fitted

REQUESTS = Path(__file__).resolve().with_name("calibration_requests.csv")


def solve(x, y):
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    z = np.clip((x - mean) / scale, -5, 5)
    target = y - y.mean()
    if z.shape[1] > len(z):
        matrix = z @ z.T + .1 * len(y) * np.eye(len(y))
        coef = z.T @ np.linalg.solve(matrix, target)
    else:
        matrix = z.T @ z + .1 * len(y) * np.eye(z.shape[1])
        coef = np.linalg.solve(matrix, z.T @ target)
    return mean, scale, coef, np.asarray(y.mean())


def read_features(rows, ref, indices, steps):
    end = 75 + 5 * steps
    windows = rows[indices[:, None], end[:, None] + np.arange(-48, 0)]
    return views(windows, rows[indices, 27:75], end, ref[indices])


def fit(data, scores):
    rows = data["rows"]
    ref = reference(rows)
    age = data["ticks"][None] - data["onset"][:, None].astype(np.float32)
    fit_rows = (data["split"] == "fit")[:, None]
    idx, steps = np.where(fit_rows & (age >= .4) & (age <= 1.6))
    training = read_features(rows, ref, idx, steps)
    with REQUESTS.open(encoding="utf8", newline="") as file:
        events = list(csv.DictReader(file))
    ids = np.array([int(row["id"]) - 1 for row in events])
    request = np.array([float(row["request_s"]) for row in events])
    times = np.rint(5 * (request - 3)).astype(int)
    np.testing.assert_allclose(data["ticks"][times], request, atol=1e-5)
    if len(np.unique(ids)) != 289 or (data["split"][ids] != "fit").any():
        raise ValueError("Expected the 289 distinct calibration requests in the fit split")
    queries = read_features(rows, ref, ids, times)
    grades = scores["retained_by_leg"][ids, times, data["leg"][ids]].astype(float) / 100
    tcn = np.clip(grades, .2, .8)
    oof = {name: np.full(len(ids), np.nan) for name in VIEWS}
    params = {}
    for fold in FOLDS:
        values = {}
        for code, leg in enumerate(LEGS):
            use = (data["leg"][idx] == code) & (data["fold"][idx] != fold)
            hold = (data["leg"][ids] == code) & (data["fold"][ids] == fold)
            if np.intersect1d(idx[use], ids[hold]).size:
                raise ValueError("Overlapping fit and prediction sets")
            for name in VIEWS:
                model = solve(training[name][use], data["scale"][idx][use])
                for field, value in zip(("center", "spread", "coef", "bias"), model):
                    values[f"{name}_{leg}_{field}"] = value
                oof[name][hold] = infer(model, queries[name][hold])
        params[fold] = values
    combined = combine(oof["paired_pose"], oof["cycle"], tcn)
    if not np.isfinite(combined).all():
        raise ValueError("Missing cross-fitted estimates")
    for fold, values in params.items():
        use = data["fold"][ids] != fold
        values["affine"] = np.polyfit(combined[use], data["scale"][ids][use], 1)
    return params


def main():
    parser = argparse.ArgumentParser(description="Refit the retained-fraction readouts using the 312 fit walks.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.features, allow_pickle=False) as f:
        data = dict(f)
    scores = cross_fitted(data, args.weights)
    for fold, coefficients in fit(data, scores).items():
        model = args.out / f"fold_model_{fold}.npz"
        if model.exists():
            raise FileExistsError(f"{model} exists. Choose a new output folder.")
        np.savez_compressed(model, **coefficients)
        print("Saved", model)


if __name__ == "__main__":
    main()
