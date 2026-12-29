import argparse
import csv
import io
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "hardware"
HZ = 25
SECONDS = 20
TICKS = np.arange(1, SECONDS * HZ + 1, dtype=np.float64) / HZ
LEGS = ("LF", "LM", "LR")
RETAINED = (0.8, 0.6, 0.4, 0.2)
AXES = ("ax", "ay", "az", "gx", "gy", "gz")
CHANNELS = (*AXES, *("std_" + a for a in AXES),
            "relative_roll_deg", "relative_pitch_deg", "relative_imu_yaw_deg",
            "forward_m", "lateral_m", "relative_lidar_yaw_deg",
            "body_vx_m_s", "body_vy_m_s", "body_wz_rad_s",
            "imu_yaw_change_480ms_deg", "lidar_yaw_change_480ms_deg")

DECISIONS = np.arange(15, 101, dtype=float) / 5


def sensor_rows(archive, path, columns, source_field, source):
    rows = []
    with io.TextIOWrapper(archive.open(path), encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        indices = [header.index(name) for name in ("trial_t", *columns)]
        valid_i, source_i = header.index("valid"), header.index(source_field)
        for row in reader:
            if row[valid_i].lower() not in ("true", "1") or row[source_i] != source:
                continue
            values = [row[i] for i in indices]
            if all(values):
                rows.append(values)
    if not rows:
        raise ValueError(f"No valid {source} measurements in {path}")
    samples = np.asarray(rows, dtype=np.float64)
    samples = samples[np.isfinite(samples).all(axis=1)]
    samples = samples[(samples[:, 0] >= 0) & (samples[:, 0] <= SECONDS)]
    if len(samples) < 2:
        raise ValueError(f"Insufficient {source} coverage in {path}")
    if np.any(np.diff(samples[:, 0]) < 0):
        samples = samples[np.argsort(samples[:, 0], kind="stable")]
    return samples[:, 0], samples[:, 1:]


def latest(t, values, ticks):
    end = np.searchsorted(t, ticks, side="right")
    data = values[np.maximum(end - 1, 0)].copy()
    data[end == 0] = 0
    return data


def trailing_std(t, values, ticks):
    right = np.searchsorted(t, ticks, side="right")
    left = np.searchsorted(t, ticks - .24, side="right")
    n = np.maximum(right - left, 1)[:, None]
    def average(x):
        prefix = np.vstack((np.zeros(x.shape[1]), np.cumsum(x, axis=0)))
        return (prefix[right] - prefix[left]) / n
    return np.sqrt(np.maximum(average(values**2) - average(values)**2, 0))


def relative_degrees(angles):
    return np.rad2deg(np.unwrap(np.deg2rad(angles), axis=0) - np.deg2rad(angles[0]))


def sensor_grid(imu_t, imu, att_t, angles, odom_t, odom, ticks):
    """Construct training/board 25 Hz rows from whitelisted measurements."""
    qx, qy, qz, qw = odom[:, 2:6].T
    heading = np.unwrap(np.arctan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz)))
    dx, dy = (odom[:, :2] - odom[0, :2]).T
    c, s = np.cos(heading[0]), np.sin(heading[0])
    body = np.column_stack((c*dx + s*dy, -s*dx + c*dy,
                            np.rad2deg(heading - heading[0]), odom[:, 6:]))
    angles = relative_degrees(angles)
    now_angles = latest(att_t, angles, ticks)
    now_body = latest(odom_t, body, ticks)
    imu_change = now_angles[:, 2] - latest(att_t, angles[:, 2], ticks - .48)
    lidar_change = now_body[:, 2] - latest(odom_t, body[:, 2], ticks - .48)
    return np.column_stack((latest(imu_t, imu, ticks), trailing_std(imu_t, imu, ticks),
                            now_angles, now_body, imu_change, lidar_change)).astype(np.float32)


CYCLE = 24
STRIDE = 5
FIRST_SAMPLE = 75


def cycle_descriptor(x, end):
    """x is [batch, tick, channel]; end is exclusive, all observations precede it."""
    segment = x[:, end-CYCLE:end]

    initial = segment[:, 0]
    final = segment[:, -1]
    dx, dy = (final[:, 15:17] - initial[:, 15:17]).T
    yaw = np.deg2rad(initial[:, 17])
    displacements = np.stack((dx*np.cos(yaw) + dy*np.sin(yaw),
                              -dx*np.sin(yaw) + dy*np.cos(yaw),
                              final[:, 14] - initial[:, 14],
                              final[:, 17] - initial[:, 17]), axis=1)
    local = segment[:, :, [*range(14), 18, 19, 20, 21, 22]]

    waveform = segment[:, :, [0, 1, 2, 3, 4, 5, 12, 13]]
    spectrum = np.fft.rfft(waveform, axis=1)[:, 1:4] / CYCLE
    phase_features = []
    for reference in (2, 4):
        ref = spectrum[:, :, reference:reference+1]
        relative = spectrum * np.conj(ref) / (np.abs(ref) + 1e-5)
        phase_features.extend([relative.real.reshape(len(x), -1),
                               relative.imag.reshape(len(x), -1)])
    return np.column_stack((local.mean(axis=1), local.std(axis=1),
                            displacements, np.abs(spectrum).reshape(len(x), -1),
                            *phase_features)).astype('f')


def describe(x):
    """Return [batch, output tick, descriptor] and relative walk times for scoring."""
    if x.ndim != 3 or x.shape[2] != len(CHANNELS) or x.shape[1] < FIRST_SAMPLE:
        raise ValueError('Expected 25 Hz sensor rows covering the 3 s startup reference')
    reference = (cycle_descriptor(x, FIRST_SAMPLE-CYCLE)
                 + cycle_descriptor(x, FIRST_SAMPLE)) * 0.5
    ends = np.arange(FIRST_SAMPLE, x.shape[1] + 1, STRIDE)
    values = np.stack([cycle_descriptor(x, end) - reference for end in ends], axis=1)
    return values, ends.astype('f') / HZ


RATE = 48.
WINDOW = 120
BANDS = ((.6,2.4),(2.4,5.),(5.,8.),(8.,12.),(12.,16.),(16.,19.),(19.,22.5),(12.,22.5))


def causal_windows(times, values, ends):
    times=np.asarray(times)
    if np.any(np.diff(times)<0):
        raise ValueError('Raw IMU times must be ordered.')
    ends=np.asarray(ends)

    last=np.searchsorted(times,ends,side='right')-1
    if np.any(last<0):
        raise ValueError('No raw IMU measurement for window.')
    ticks=ends[:,None]-np.arange(WINDOW-1,-1,-1)/RATE
    right=np.minimum(np.searchsorted(times,ticks),last[:,None]).clip(min=0)
    left=(right-1).clip(min=0)
    dt=times[right]-times[left]
    blend=((ticks-times[left])/np.maximum(dt,1e-9)).clip(0,1)
    return values[left]+blend[:,:,None]*(values[right]-values[left])


def descriptors(w):
    n,len_w,axes=w.shape
    window=np.hanning(len_w)[None,:,None]
    norm=np.mean(window**2)
    zero=w-w.mean(axis=1,keepdims=True)
    spec=np.fft.rfft(zero*window,axis=1)
    power=2*abs(spec/len_w)**2/norm
    hz=np.fft.rfftfreq(len_w,1/RATE)
    arrays=[]
    names=[]
    def add(v,p):
        arrays.append(v)
        names.extend([p+'.'+a for a in AXES])
    for lo,hi in BANDS:
        band=(hz>=lo)&(hz<hi)
        add(np.sqrt(power[:,band].sum(1)),f'band{lo:g}-{hi:g}')
    for q in (.5,.9,.98):
        add(np.quantile(abs(zero),q,axis=1),f'abs_q{q:g}')
    increments=np.diff(w,axis=1)*RATE
    for q in (.5,.9,.98):
        add(np.quantile(abs(increments),q,axis=1),f'jerk_q{q:g}')

    angle=2*np.pi*np.arange(len_w)/RATE
    phase=np.angle((zero[:,:,1]*window[:,:,0])@np.exp(-1j*angle))
    angle=angle[None,:]+phase[:,None]
    for lo,hi in ((4,12),(12,22.5)):
        mask=(hz>=lo)&(hz<=hi)
        high=np.fft.irfft(spec*mask[None,:,None],n=len_w,axis=1)
        for k in range(6):
            weight=(np.maximum(np.cos(angle-k*np.pi/3),0)**4)[:,:,None]
            rms=np.sqrt((weight*high**2).sum(1)/((weight*window**2).sum(1)+1e-8))
            add(rms,f'phase{k}.band{lo:g}-{hi:g}')
        for k,axis in enumerate((np.cos(angle),np.sin(angle))):
            response=(axis[:,:,None]*high**2).sum(1)/(high**2).sum(1).clip(1e-8)
            add(response,f'asym{k}.band{lo:g}-{hi:g}')
    return np.column_stack(arrays),names


def features(times, values, ends):
    """Batch or single-tick path. Requires an initial nominal reference through 3 s."""
    ends=np.asarray(ends,dtype=float)
    if np.any(ends<3):
        raise ValueError('A 3 s nominal period is required.')
    raw,names=descriptors(causal_windows(times,values,np.r_[3.,ends]))
    ref=raw[0]
    change=raw[1:]-ref

    floors=np.tile([.025,.025,.035,.01,.01,.01],len(names)//6)
    rel=change/(abs(ref)+floors)
    return np.column_stack((change,rel)).astype('f'), names+['relative.'+name for name in names]


def select(names):
    groups = ('band8-12', 'band12-16', 'band16-19', 'band19-22.5', 'jerk_q0.9',
              'jerk_q0.98', 'asym0.band12-22.5', 'asym1.band12-22.5')
    return [names.index(f'{group}.{axis}') for group in groups for axis in AXES]


def native_features(times, axes, ticks):
    values, names = features(times, axes, ticks)
    return values[:,select(names)]


def sensor_ok(streams, end):
    for times in streams:
        recent = times[(end-3 <= times) & (times <= end)]
        if np.diff(np.r_[end-3, recent, end]).max() > .5:
            return False
    return True


def load_walk(archive, uid):
    ti, imu = sensor_rows(archive, f"{uid}/imu.csv", AXES, "kind", "raw")
    ta, angles = sensor_rows(archive, f"{uid}/attitude.csv",
                             ("roll_deg", "pitch_deg", "yaw_deg"), "source", "/imu")
    to, odom = sensor_rows(archive, f"{uid}/trajectory.csv",
                           ("x", "y", "qx", "qy", "qz", "qw", "vx", "vy", "wz"),
                           "estimator", "rf2o_laser_odometry")
    rows = sensor_grid(ti, imu, ta, angles, to, odom, TICKS)
    native = native_features(ti, imu, DECISIONS)
    valid = [sensor_ok((ti, ta, to), end) for end in DECISIONS]
    return rows, native, valid


def build(data_dir):
    with (data_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    if [int(row["id"]) for row in manifest] != list(range(1, 481)):
        raise ValueError("Expected 480 consecutive walk IDs")
    walks = []
    with ExitStack() as stack:
        opened = {}
        for i, row in enumerate(manifest, 1):
            name = row["archive"]
            if Path(name).name != name or not name.endswith(".zip"):
                raise ValueError("Unexpected archive name")
            if name not in opened:
                opened[name] = stack.enter_context(zipfile.ZipFile(data_dir / name))
            uid = f"trial_{i:04d}"
            if row["trial_id"] != uid:
                raise ValueError("Manifest trial does not match its numeric ID")
            walks.append(load_walk(opened[name], uid))
            if i % 120 == 0:
                print(f"Processed {i}/480 walks", flush=True)

    rows, native, valid = map(np.stack, zip(*walks))
    cycles, ticks = describe(rows)
    x = np.concatenate((cycles, native), axis=-1).astype(np.float32)
    if x.shape != (480, 86, 210) or not np.isfinite(x).all():
        raise ValueError("Invalid diagnostic features")
    return dict(x=x, rows=rows, valid=valid, ticks=ticks,
                ids=np.arange(1, 481),
                leg=np.array([LEGS.index(r["leg"]) for r in manifest], dtype=np.int64),
                scale=np.array([float(r["alpha"]) for r in manifest]),
                onset=np.array([float(r["onset_s"]) for r in manifest]),
                split=np.array([r["split"] for r in manifest]),
                fold=np.array([int(r["oof_fold"]) for r in manifest]))


def main():
    parser = argparse.ArgumentParser(description="Build causal TCN features from the four hardware archives.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        parser.error("--out must end in .npz")
    data = build(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    print("Saved", args.out, data["x"].shape)


if __name__ == "__main__":
    main()
