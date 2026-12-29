# Matched missions in Gazebo

Run the checks from the repository root with a standard Python interpreter. Rebuild the figure with Pillow.

```sh
python data/simulation/check.py
python -m pip install Pillow
python data/simulation/plot.py
```

In the [comparison data](comparison.csv), CEDI had the same outcome for each matched scenario at the two widest settings. The request times and returns can still differ.

## Files and keys

| File | Unit of observation | Scope |
|---|---|---|
| [comparison.csv](comparison.csv) | One policy, width and case | 4 policies × 3 widths × 480 cases |
| [sensitivity.csv](sensitivity.csv) | One width and case under CEDI | 12 widths × 480 cases |
| [Evaluation profiles](../../policy/data/evaluation_cases.csv) | One case | 480 cases |
| [Policy replay](../../policy/) | Decision history and action sequence | All 5,760 comparison runs |

Each width covers three left legs, four retained fractions, four onset times (3.8, 4.8, 6.2 and 7.2 s) and ten motion profiles per cell. Match `case_id` across policies and widths. The `trial_id` identifies the physical walk supplying a motion profile. The simulated fault can differ from the one in that walk. Compare `width_cm` with a tolerance or round it to eight decimal places. Differences in the final decimal digits reflect serialization. The tables share 1,440 records, leaving **10,080 distinct simulation outcomes**. Count each shared result once.

## Interpreting columns

- **Inputs.** `leg`, `alpha`, `onset_s` and `width_cm` describe the injected fault and bridge. The width is for one deck. `code` encodes the nominal width in hundredths of a centimetre. `fold` identifies the sensor split.
- **Timing.** `request_s` is the time of the request. `tau_s` and `activation_s` give the effective start of compensation. `true_injected_s` and `actual_fault_s` give the realized injection time. Missing timestamps indicate that the corresponding event was absent. The unit is seconds from the start of the walk.
- **Selection.** `leg_correct` and `correct_takeover` denote valid compensation. `wrong_leg` identifies compensation for the wrong leg. `premature` and `early` flag compensation before fault onset. For conditional leg accuracy, divide the number of correct cases by the number with active compensation. For valid compensation rate, use all missions.
- **Safety.** `safety` and `protective_braking` count monitor interventions. `pre_guard` and `post_guard` distinguish the two sides of compensation onset. `abort` and `policy_abort` identify the policy action. These fields preserve the command source. All 229 CEDI stops in the matched comparison came from the monitor. A mission may have valid compensation and then end in a stop. Stalls are separate.
- **Outcomes.** `score` is mission return in points. `success` requires correct arrival. `label` is the mutually exclusive outcome used for coloring. Additional fields report the terminal event, progress, estimated retained fraction and absolute severity error in percentage points.

The stored policy histories support replay of the actions previously taken. Evaluating new actions in closed loop requires fresh physical simulation.
