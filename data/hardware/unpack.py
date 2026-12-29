import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
NAMES = ("imu.csv", "attitude.csv", "trajectory.csv", "metadata.json")
ARCHIVES = tuple(f"walks_{n:03d}_{n + 119:03d}.zip" for n in (1, 121, 241, 361))


def manifest():
    sums = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        sums[name] = digest
    for name in ("manifest.csv", *ARCHIVES):
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sums[name]:
            raise ValueError(f"Checksum mismatch for {name}")
    with (ROOT / "manifest.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter((r["leg"], r["alpha"], r["split"]) for r in rows)
    expected = {(leg, alpha, split): n
                for leg in ("LF", "LM", "LR")
                for alpha in ("0.2", "0.4", "0.6", "0.8")
                for split, n in (("fit", 26), ("validation", 6), ("test", 8))}
    if counts != expected:
        raise ValueError("Unexpected condition or split counts")
    for i, row in enumerate(rows):
        if (row["id"], row["trial_id"], row["archive"]) != (
                str(i + 1), f"trial_{i + 1:04d}", ARCHIVES[i // 120]):
            raise ValueError(f"Unexpected record at row {i + 1}")
    return rows


def verify_member(row, name, contents):
    if name == "metadata.json":
        meta = json.loads(contents)
        if (meta["trial_id"], meta["condition"], meta["scale"], meta["onset_s"]) != (
                row["trial_id"], row["leg"], float(row["alpha"]), float(row["onset_s"])):
            raise ValueError(f"Label mismatch in {row['trial_id']}")
    elif contents.count(b"\n") - 1 != int(row[Path(name).stem + "_rows"]):
        raise ValueError(f"Row count mismatch in {row['trial_id']}/{name}")


def unpack(destination):
    rows = manifest()
    created = 0
    for archive in ARCHIVES:
        group = [row for row in rows if row["archive"] == archive]
        with ZipFile(ROOT / archive) as z:
            names = {f"{row['trial_id']}/{file}" for row in group for file in NAMES}
            if len(z.namelist()) != len(names) or set(z.namelist()) != names:
                raise ValueError(f"Unexpected member list for {archive}")
            for row in group:
                for file in NAMES:
                    name = f"{row['trial_id']}/{file}"
                    data = z.read(name)
                    verify_member(row, file, data)
                    if destination is None:
                        continue
                    target = destination / name
                    if target.parent.is_symlink() or target.is_symlink():
                        raise ValueError(f"Unexpected symbolic link at {target}")
                    if target.exists():
                        if target.read_bytes() != data:
                            raise FileExistsError(f"Preserving modified file {target}")
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as f:
                        f.write(data)
                    created += 1
    print(f"Verified {len(rows)} walks across {len(ARCHIVES)} archives.")
    if destination is not None:
        print(f"Wrote {created} new files to {destination}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and unpack the JetHexa walks.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", help="Check the archives without writing files.")
    group.add_argument("--output", type=Path, default=ROOT / "walks", help="Choose an extraction directory.")
    args = parser.parse_args()
    unpack(None if args.verify_only else args.output)
