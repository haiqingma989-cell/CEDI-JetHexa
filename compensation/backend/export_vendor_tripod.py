"""Regenerate the 50 Hz front-walking angle table using the VM vendor SDK."""
import argparse
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("vendor_tripod_rad.csv"))
    args = parser.parse_args()
    sys.path[:0] = [str(args.driver / package) for package in ("controller", "kinematics")]
    from controller import build_in_pose, move
    from kinematics import kinematics

    def angles(pose):

        q = [kinematics.set_leg_position(i, foot) for i, foot in enumerate(pose, 1)]
        return np.asarray(q)[[0, 1, 2, 5, 4, 3]].ravel()

    neutral = build_in_pose.DEFAULT_POSE
    params = move.MovingParams(gait=2, stride=45., height=15., direction=0., rotation=0.,
                               period=.96, forever=True, relative_h=False)
    generator = move.MovingGenerator(params)
    next(generator)
    rows = [angles(neutral)]
    for _ in range(48):
        pose, *_ = generator.send((neutral, "running"))
        rows.append(angles(pose))
    names = [f"{part}_{leg}_joint" for leg in ("LF", "LM", "LR", "RF", "RM", "RR")
             for part in ("coxa", "femur", "tibla")]
    np.savetxt(args.output, rows, fmt="%.10f", delimiter=",", header=",".join(names), comments="")


if __name__ == "__main__":
    main()
