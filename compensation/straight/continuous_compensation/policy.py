"""Continuous gain schedule for LF, LM or LR. Inputs are the estimated leg and remaining travel."""
import math
import numpy as np

LEGS = ("LF", "LM", "LR")
ANCHORS = (.2, .4, .6, .8)


def policy_for(estimated_leg, estimated_retained, payload):
    if estimated_leg not in LEGS:
        raise ValueError("Expected LF, LM or LR.")
    fraction = float(estimated_retained)
    if not math.isfinite(fraction) or not ANCHORS[0] <= fraction <= ANCHORS[-1]:
        raise ValueError("Expected a retained-travel fraction in [0.20, 0.80].")
    curve = payload["by_leg"][estimated_leg]
    knots = np.asarray(curve["retained"], dtype=float)
    gains = np.asarray(curve["gains"], dtype=float)
    j = np.searchsorted(knots, fraction, side="right").clip(1, len(knots) - 1)
    weight = (fraction - knots[j-1]) / (knots[j] - knots[j-1])
    output = (1.-weight)*gains[j-1] + weight*gains[j]
    return {"weights": output.tolist(), "odom_imu_mix": 1.}


def policy_from_diagnosis(decision, payload):
    """Call once at takeover with the board's selected diagnosis; no command metadata required."""
    if not decision.get("sensor_valid") or decision.get("leg") not in LEGS:
        return None
    pct = decision.get("retained_pct")
    if pct is None or not math.isfinite(float(pct)):
        return None

    fraction = min(ANCHORS[-1], max(ANCHORS[0], float(pct)/100.))
    return policy_for(decision["leg"], fraction, payload)
