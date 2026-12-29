"""Audit the paired simulator outputs and calculate the reported metrics."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = ("Bayes", "VoI", "DDQN", "CEDI")


def read(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity checks")
    paired = read("comparison.csv")
    sweep = read("sensitivity.csv")
    cases = {r["case_id"]: r for r in read("../../policy/data/evaluation_cases.csv")}
    assert len(cases) == 480 and len(paired) == len(sweep) == 5760
    assert len({r["trial_id"] for r in cases.values()}) == 480
    widths = sorted({float(r["width_cm"]) for r in paired})
    levels = sorted({float(r["width_cm"]) for r in sweep})
    assert len(widths) == 3 and len(levels) == 12
    full = {(round(float(r["width_cm"]), 8), r["case_id"]): r for r in sweep}
    assert len(full) == len(sweep)
    for r in paired + sweep:
        case = cases[r["case_id"]]
        assert (r["leg"], r["trial_id"]) == (case["leg"], case["trial_id"])
        assert all(float(r[k]) == float(case[k]) for k in ("alpha", "onset_s"))
    print("Method   Arrivals   Success   Mean return   Correct / active   Leg accuracy")
    for method in METHODS:
        rows = [r for r in paired if r["method"] == method]
        assert len(rows) == 1440
        for width in widths:
            panel = [r for r in rows if float(r["width_cm"]) == width]
            assert Counter(r["case_id"] for r in panel) == Counter(cases.keys())
        hits = total(rows, "success")
        n = total(rows, "leg_correct")
        active = sum(bool(r["tau_s"]) for r in rows)
        score = mean(float(r["score"]) for r in rows)
        print(f"{method:6}  {hits:4}/1440   {hits/14.4:6.2f}%  {score:10.4f}         {n:4}/{active:4}         {100*n/active:5.2f}%")
        if method == "CEDI":
            for r in rows:
                s = full[round(float(r["width_cm"]), 8), r["case_id"]]
                assert abs(float(s["score"])-float(r["score"])) < 1e-7
                for key, other in (("success","success"),("leg_correct","correct_takeover"),
                                   ("safety","protective_braking"),("abort","policy_abort")):
                    assert r[key] == s[other]
            print(f"CEDI safety monitor {total(rows,'safety')}, policy abort {total(rows,'abort')}, stalls {total(rows,'stall')}")
    print("\nWidth (cm)   Valid compensation   Monitor stops   Policy aborts   Success")
    for w in levels:
        rows = [r for r in sweep if float(r["width_cm"]) == w]
        assert len(rows) == 480 and {r["case_id"] for r in rows} == cases.keys()
        assert len(Counter((r["leg"],r["alpha"]) for r in rows)) == 12
        assert all(int(r["protective_braking"]) == int(r["pre_guard"]) + int(r["post_guard"]) for r in rows)
        print(f"{w:8.2f}     {total(rows,'correct_takeover'):10}          {total(rows,'protective_braking'):7}          {total(rows,'policy_abort'):5}        {total(rows,'success'):6}")
    print("\nVerified 1,440 shared CEDI episodes. Unique simulator outcomes:", len(paired)+len(sweep)-1440)


if __name__ == "__main__":
    main()
