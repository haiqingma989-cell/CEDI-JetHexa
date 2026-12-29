"""Continuous Gazebo plant between the four existing calibrated actuator profiles."""
from bisect import bisect_left
from math import isfinite


ANCHORS = (0.2, 0.4, 0.6, 0.8)
LEGS = ("LF", "LM", "LR")
FIELDS = ("stroke", "side", "middle", "trim", "lift", "middle_height")


def bracket(retained):
    """Bracket a remaining-travel fraction without extrapolation."""
    if not isfinite(retained) or not ANCHORS[0] <= retained <= ANCHORS[-1]:
        raise ValueError("The calibrated range is 0.20 through 0.80 retained travel.")
    i = bisect_left(ANCHORS, retained)
    hi = ANCHORS[i]
    if retained == hi:
        return hi, hi, 0.
    lo = ANCHORS[i-1]
    return lo, hi, (retained-lo)/(hi-lo)


def plant_for(leg, retained, calibration):
    """Effective Gazebo parameters after injection. Apply retained separately to the three joints.

    Nominal (pre-fault) physics must still use calibration["nominal"]. Motion and
    contact follow the simulator. This function does not interpolate output poses.
    """
    if leg not in LEGS:
        raise ValueError(f"Unsupported leg {leg!r}")
    lo, hi, alpha = bracket(retained)
    def at(ratio):
        p = calibration["cells"][f"{leg}_{round(100*ratio):02d}"]["actuator"]
        if set(p) != set(FIELDS) or not all(isfinite(p[k]) for k in FIELDS):
            raise ValueError(f"Invalid actuator profile for {leg} at {ratio}")
        return p
    first = at(lo)
    if lo == hi:
        return dict(first)
    second = at(hi)
    return {k: (1.-alpha)*first[k] + alpha*second[k] for k in FIELDS}
