"""Check the published data, model replays and result tables without robot access."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("\n>>> python", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    output = parser.parse_args().work.resolve()
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features.npz"
    run("data/hardware/unpack.py", "--verify-only")
    run("diagnosis/preprocess.py", "--out", features)
    with np.load(features, allow_pickle=False) as f:
        x = f["x"].astype("<f4", copy=False)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
    if digest == "cfc4f681142ed2b932015372c01a673fa5111dee72ef46ecffef05b75de21a48":
        print("Feature tensor matches the reference byte for byte", flush=True)
    else:
        print("Feature bytes differ from the reference. Checking numerical results.", flush=True)
    run("diagnosis/evaluate.py", "--features", features, "--out", output / "diagnosis", "--verify")
    run("policy/replay.py")
    run("policy/infer.py", "--verify")
    run("data/simulation/check.py")
    run("compensation/fit.py")
    print("\nAll numerical replay checks passed.")


if __name__ == "__main__":
    main()
