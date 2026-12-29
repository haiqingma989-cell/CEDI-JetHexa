import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runtime import ContinuousRecognizer, FOLDS, SEEDS, checkpoint_names, training_indices

DT = 0.2


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.left_context = 2*dilation
        self.temporal = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, h):
        left = h[:, :, :1].expand(-1, -1, self.left_context)
        z = self.temporal(torch.cat((left, h), dim=-1))
        return h + self.mix(nn.functional.silu(z))


def trailing(x, frames):
    padded = torch.cat((x[:, :, :1].expand(-1, -1, frames-1), x), dim=2)
    return F.avg_pool1d(padded, frames, stride=1)


class ContinuousTCN(nn.Module):
    """Shared causal embedding, fault and leg logits, three scalar regression heads."""
    def __init__(self, center, spread):
        super().__init__()
        self.register_buffer('center', torch.as_tensor(center).float())
        self.register_buffer('spread', torch.as_tensor(spread).float())
        width = 40
        self.input = nn.Conv1d(len(center), width, 1)
        self.blocks = nn.Sequential(*(nn.Sequential(CausalBlock(width, dilation), nn.Dropout(.1))
                                      for dilation in (1, 2, 4, 8)))
        self.head = nn.Sequential(nn.Conv1d(3*width, width, 1), nn.SiLU(), nn.Dropout(.1),
                                  nn.Conv1d(width, 7, 1))

    def forward(self, x):
        x = ((x-self.center)/self.spread).clamp(-7,7)
        h = self.blocks(F.silu(self.input(x.transpose(1,2))))
        h = torch.cat((h, trailing(h,5), trailing(h,16)),dim=1)
        scores = self.head(h).transpose(1,2)

        return scores[:,:,0], scores[:,:,1:4], scores[:,:,4:]


def augmented_examples(x, t, onset, rng):
    examples, targets = [], []
    for trial, injected in zip(x, onset):
        post = int(np.searchsorted(t, injected))
        if rng.random() < .25:
            examples.append(trial)
            targets.append(t - injected)
            continue
        if rng.random() < .12:
            indices = nominal_indices(len(t), post, rng)
            examples.append(trial[indices])
            targets.append(np.full(len(t), -1., dtype='f'))
            continue
        lead = rng.integers(2, 43)
        prefix = trial[nominal_indices(lead, post, rng)]
        tail = trial[post:]
        if lead + len(tail) < len(t):
            pad = len(t) - lead - len(tail)
            sequence = np.concatenate((prefix, tail, np.repeat(tail[-1:], pad, axis=0)))
        else:
            sequence = np.concatenate((prefix, tail))[:len(t)]
        signed_age = (np.arange(len(t), dtype='f') - lead)*DT + (t[post] - injected)
        signed_age[lead+len(tail):] = np.nan
        examples.append(sequence)
        targets.append(signed_age)
    return np.stack(examples), np.stack(targets)


def nominal_indices(length, count, rng):
    period = 2*(count-1)
    idx = (np.arange(length) + rng.integers(period)) % period
    return np.minimum(idx, period-idx)


def training_batch(x, ticks, data, indices, sources, rng):
    """Mix the response of two training walks of the same leg and different scales."""
    scale = data['scale']
    leg = data['leg']
    onset = data['onset']
    paired = np.array([rng.choice(sources[(leg[sources] == leg[i]) & (scale[sources] != scale[i])])
                       for i in indices])
    n = len(indices)
    blend = rng.uniform(0, 1, size=n)
    anchor = np.searchsorted(ticks, onset[indices])
    other = np.searchsorted(ticks, onset[paired])
    tap = (np.arange(len(ticks))[None] + (other-anchor)[:, None]).clip(0, len(ticks)-1)
    mixed = x[indices] + blend[:, None, None] * (x[paired[:, None], tap] - x[indices])
    seq, signed = augmented_examples(np.concatenate((x[indices], mixed)).astype('f'),
                                     ticks, np.tile(onset[indices], 2), rng)
    label = np.concatenate((scale[indices], scale[indices] + blend*(scale[paired]-scale[indices])))
    return seq, signed, np.tile(leg[indices], 2), ((label-.5)*10).astype('f')


def train(x, ticks, data, indices, device, epochs=55, seed=SEEDS[0]):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    center = np.median(x[indices], axis=(0, 1))
    spread = np.percentile(np.abs(x[indices] - center), 80, axis=(0, 1))
    net = ContinuousTCN(center, np.maximum(spread, 1e-5)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.004)
    for epoch in range(epochs):
        for group in opt.param_groups:
            group['lr'] = .0012*(.55**(epoch//35))
        for group in np.array_split(rng.permutation(indices), 8):
            xb, signed, leg, scale = [torch.from_numpy(v).to(device) for v in
                                       training_batch(x, ticks, data, group, indices, rng)]
            fault, leg_logits, grades = net(xb)
            pre, post, good = signed < 0, signed >= 0, signed >= .4
            gate = .5*(F.softplus(fault[pre]).mean() + F.softplus(-fault[post]).mean())
            true_leg = leg[:, None].expand_as(fault)[good]
            weight = 1. + ((signed[good] >= 1.) & (signed[good] <= 4.)).float()
            raw_location = F.cross_entropy(leg_logits[good], true_leg, reduction='none', label_smoothing=.035)
            raw_scale = F.smooth_l1_loss(grades[good].gather(1, true_leg[:, None])[:, 0],
                                         scale[:, None].expand_as(fault)[good], reduction='none', beta=.6)
            neutral = -leg_logits[pre].log_softmax(-1).mean() - np.log(3)
            loss = gate + (weight*(raw_location + raw_scale)).sum()/weight.sum() + .30*neutral
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.)
            opt.step()
    return net.eval()


def verify_export(net, probe, weights):
    net = net.cpu().eval()
    runtime = ContinuousRecognizer(weights)
    with torch.no_grad():
        alarm, legs, grade = net(torch.from_numpy(probe))
        expected = {
            "p_fault": alarm.sigmoid().numpy(),
            "p_leg": legs.softmax(-1).numpy(),
            "retained_by_leg": (50 + 10 * grade.numpy()).clip(0, 100),
        }
    for length in (1, 8, 29, probe.shape[1]):
        output = runtime.predict(probe[:, :length])
        for key, values in expected.items():
            atol = .003 if key == "retained_by_leg" else 2e-5
            np.testing.assert_allclose(output[key], values[:, :length], rtol=1e-5, atol=atol)


def main():
    parser = argparse.ArgumentParser(description="Train TCN fold models or the full deployment ensemble.")
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["replay", "deployment", "both"], default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=55)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Specify at least one training epoch")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    with np.load(args.features, allow_pickle=False) as src:
        data = dict(src)
    x, ticks = data["x"], data["ticks"]
    data["onset"] = data["onset"].astype(np.float32)
    targets = list(FOLDS) if args.mode != "deployment" else []
    if args.mode != "replay":
        targets.append("all")
    for fold in targets:
        indices = training_indices(data, fold)
        for name in checkpoint_names(fold):
            path = args.out / name
            if path.exists():
                raise FileExistsError(f"{path} exists. Use a new output directory.")
            seed = int(path.stem.split("seed")[-1])
            print(f"Training {name} with {len(indices)} walks on {args.device}", flush=True)
            net = train(x, ticks, data, indices, args.device, epochs=args.epochs, seed=seed).cpu()
            weights = {key: value.detach().numpy() for key, value in net.state_dict().items()}
            verify_export(net, x[::119], weights)
            np.savez_compressed(path, **weights)
            print(f"Verified NumPy inference and saved {path}", flush=True)


if __name__ == "__main__":
    main()
