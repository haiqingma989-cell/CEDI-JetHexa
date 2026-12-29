from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights"
SEEDS = (311, 607, 911)
FOLDS = (-1, 0, 1, 2, 3)


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -80., 80.)))


def affine(x, weights, name):
    return x @ weights[name + '.weight'][:, :, 0].T + weights[name + '.bias']


def trailing(x, width):
    pad = np.repeat(x[:, :1], width - 1, axis=1)
    source = np.concatenate((pad, x), axis=1)
    return np.lib.stride_tricks.sliding_window_view(source, width, axis=1).mean(axis=-1)


class ContinuousRecognizer:
    def __init__(self, weights):
        self.weights = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(dict(archive.items()))

    def predict(self, descriptors):
        w = self.weights
        x = np.clip((descriptors - w['center']) / w['spread'], -7, 7)
        h = affine(x, w, 'input')
        h = h * sigmoid(h)
        for index, dilation in enumerate((1, 2, 4, 8)):
            prefix = f'blocks.{index}.0.'
            padded = np.concatenate((np.repeat(h[:, :1], 2*dilation, axis=1), h), axis=1)
            kernel = w[prefix+'temporal.weight']
            z = sum(padded[:, k*dilation:k*dilation+h.shape[1]] @ kernel[:, :, k].T
                    for k in range(3)) + w[prefix+'temporal.bias']
            h = h + affine(z * sigmoid(z), w, prefix+'mix')
        z = affine(np.concatenate((h, trailing(h, 5), trailing(h, 16)), axis=-1), w, 'head.0')
        out = affine(z * sigmoid(z), w, 'head.3')
        leg = out[:, :, 1:4]
        p = np.exp(leg-leg.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        pct = (50 + 10*out[:, :, 4:]).clip(0, 100)
        selected = np.take_along_axis(pct, p.argmax(-1)[..., None], axis=-1)[..., 0]
        return {'p_fault': sigmoid(out[:, :, 0]), 'p_leg': p,
                'retained_pct': selected, 'retained_by_leg': pct}


def training_indices(data, fold):
    if fold == "all":
        return np.arange(len(data["ids"]))
    if fold not in FOLDS:
        raise ValueError(f"Unknown fold {fold}")
    keep = (data["split"] == "fit") & (data["fold"] != fold)
    return np.flatnonzero(keep)


def checkpoint_names(fold):
    if fold == "all":
        return [f"native_tcn_480_seed{seed}.npz" for seed in SEEDS]
    seeds = SEEDS if fold == -1 else SEEDS[:1]
    return [f"fold{fold}_seed{seed}.npz" for seed in seeds]


def predict_ensemble(x, paths, check_causality=False):
    outputs = []
    for path in paths:
        model = ContinuousRecognizer.load(path)
        values = model.predict(x)
        if check_causality:
            for size in (5, 13, 22, 39):
                prefix = model.predict(x[:, :size])
                for k in ("p_fault", "p_leg", "retained_by_leg"):
                    atol = .003 if k == "retained_by_leg" else 2e-5
                    np.testing.assert_allclose(prefix[k], values[k][:, :size], atol=atol, rtol=1e-5)
        outputs.append(values)
    result = {k: np.mean([v[k] for v in outputs], axis=0)
              for k in ("p_fault", "p_leg", "retained_by_leg")}
    result["retained_pct"] = np.take_along_axis(
        result["retained_by_leg"], result["p_leg"].argmax(-1)[..., None], axis=-1
    )[..., 0]
    result["age"] = .2 * np.cumsum(result["p_fault"], axis=1)
    return result


def cross_fitted(data, weights=DEFAULT_WEIGHTS, check_causality=False):
    x = data["x"]
    if not np.array_equal(data["fold"] == -1, data["split"] != "fit"):
        raise ValueError("Inconsistent split and fold assignments")
    combined = {}
    seen = np.zeros(len(x), dtype=bool)
    for fold in FOLDS:
        ix = np.flatnonzero(data["fold"] == fold)
        if np.intersect1d(ix, training_indices(data, fold)).size:
            raise ValueError("Training walk in its own scoring set")
        paths = [weights / name for name in checkpoint_names(fold)]
        scores = predict_ensemble(x[ix], paths, check_causality)
        for name, vals in scores.items():
            if name not in combined:
                combined[name] = np.empty((len(x), *vals.shape[1:]), dtype=vals.dtype)
            combined[name][ix] = vals
        seen[ix] = True
    if not seen.all() or any(not np.isfinite(v).all() for v in combined.values()):
        raise ValueError("Incomplete fold predictions")
    return combined
