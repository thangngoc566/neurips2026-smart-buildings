# Smart Buildings Foundation Model Competition — Starter Kit

Develop a single control policy that operates the HVAC systems of commercial
buildings across a range of layouts and weather conditions, deciding when to
run each air handler and the hot-water pump, setting their temperature and
pressure setpoints, and dividing the resulting air between zones to jointly
minimize energy cost and carbon emissions while maintaining occupant comfort.

![The controlled building and its HVAC equipment](images/device_locations.png)

The evaluation spans **6 buildings × 5 weather regimes = 30 scenarios**. A
submission is one policy that must generalize across all of them.

The competition runs on Kaggle. For the rules, the leaderboard, the submission
template and how to enter, see the competition page:
**<https://www.kaggle.com/competitions/neurips-2026-smart-buildings/>**

## Task

**Action (hybrid, per step):** for each air handler and the hot-water pump, a
discrete on/off run command plus continuous supply-air temperature, static
pressure and recirculation setpoints (and supply-water temperature and
differential pressure for the pump); and for each VAV box, a damper position and
a reheat valve position. Actions are normalized to `[-1, 1]` (continuous) and
`{0, 1}` (discrete). For a building with `K` air handlers and `V` zones, the
discrete action has shape `K+1` and the continuous action has shape `3K+2+2V`.

The air handler picks one supply-air temperature for every zone it serves, so
the per-zone dampers and reheat valves are the only place a per-zone decision
can be made. Ventilation floors are enforced by the simulator: a running air
handler holds a minimum static pressure and cannot recirculate more than 70%,
and every damper is floored at 10% open, so "close everything" is not available
as an energy strategy.

**Observation (per step, length scales with the building):**
- Per zone: air temperature, current heating/cooling setpoints, damper position, reheat valve position, airflow setpoint
- Per air handler: supply-air temperature, static pressure, airflow (sensed + setpoints), recirculation, cooling-request count, fan run status
- Hot-water system: supply water temperature (sensed + setpoint)
- Building-level occupancy count and comfort-schedule flags (in comfort mode now / soon)
- Outside air temperature
- Time of day and day of week (cyclically encoded)

**Reward (per step):** a weighted trade-off of occupant productivity/comfort
minus energy cost minus carbon emissions (weights 0.6 / 0.2 / 0.2).

Because the number of air handlers and zones differs per building, both the
observation and action vectors change shape per building — there is no fixed
input/output layout to memorize. Your policy also receives a **building
metadata** dict at construction time (action indices, observation field names,
zone-to-AHU assignment, floor plan, schedule, normalization constants) so it
can adapt to each building's structure.

![Buildings differ in floor plan, zone count, and air-handler assignment](images/floorplan_variability.png)

Each building is partitioned into zones served by a handful of air handlers, and
the partition differs from building to building — the policy must infer the
right control strategy from structure and live observations rather than recall
fixed setpoints. A single day's rollout tracks zone temperatures against the
comfort band, the per-step reward, and occupancy:

![One day of a rollout: temperatures, reward, and occupancy](images/overview.png)

## Layout

```
smart_buildings/
  smart_control/            # the building simulator (environment, simulator, reward, models, proto, utils)
  baselines/                # reference policies you are scored against
  buildings/                # the 6 building definitions the set is built from
  weather/                  # weather presets (6 recorded stations; the set uses 5)
  training_scenarios/       # 30 generated scenarios (building × weather), each with config.gin
  run_floor_generator.py    # sample new building configs
  run_scenario_generator.py # building × weather -> runnable scenarios
  run_environment.py        # load one scenario, inspect its spaces, smoke-test it
  evaluate.py               # test YOUR policy on scenarios (env loading, rollout, POLICY_MAP)
images/                     # figures used in this README
```

## Install

```bash
pip install -e .
```

## Quickstart

```bash
# 1. Look at one scenario: its action/observation spaces and a quick rollout
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1

# 2. Evaluate the starter policy on all 30 scenarios
python -m smart_buildings.evaluate
```

That runs `transfer`, the starter policy in
`smart_buildings/baselines/transfer_policy.py`. As shipped it returns the zero
action every step, so the evaluator works out of the box and you have a running
shape to edit. **That file is where you write your policy.**

The 30 scenarios are 6 buildings against 30 weather strips, paired so that each
building sees one strip per station and no strip is used twice. Strips are named
`<station>_<n>` for the five stations in the set — `fairbanks`, `denver`,
`atlanta`, `phoenix` and `singapore` — so `fairbanks_1`, `phoenix_6`, and so on.
A sixth station, `minneapolis`, still ships as generator input, but no shipped
scenario uses it. `training_set.yaml` is what defines the set.

Each strip replays a different 30-day window of recorded 2023 hourly station
data, which is 8,640 steps at the five-minute timestep. Every step is scored;
there is no warm-up period. There is no synthetic weather option. Buildings
differ in envelope construction as well as in geometry, so two buildings under
the same station still behave differently.

The pairing is listed in `smart_buildings/training_set.yaml`. Not every
building/strip combination exists, so check what a building has with
`ls smart_buildings/training_scenarios/building_train_1`.

## Writing your policy

**Edit `smart_buildings/baselines/transfer_policy.py`.** It carries the full
interface contract in its module docstring — action layout, observation layout,
what each setpoint physically does, and the traps. Read that first;
it is the reference, not this section.

A policy is a plain Python class with two methods. No base class, nothing to
subclass:

```python
class TransferPolicy:
    def __init__(self, building_meta_data, action_spec):
        # building_meta_data: dict with action indices, observation field names,
        #   zone-to-AHU assignment, floor plan, schedule, normalization stats, ...
        # action_spec: the hybrid action spec for this building
        ...

    def get_action(self, obs) -> dict:
        # return {"continuous_action": np.float32[3K+2+2V],
        #         "discrete_action":   np.int32[K+1]}
        ...
```

Keep the class name and you need change nothing else — it is already registered
in `POLICY_MAP`. Rename it, or add a second policy, and register it there under
whatever key you want to pass to `--policies`.

Two things worth repeating from the docstring. **The continuous action is
interleaved**, `[temp_0, pressure_0, recirc_0, temp_1, ...]` with the two
water-system entries appended and the zone entries after those. Read
`building_meta_data["temp_indices"]`, `["pressure_indices"]`,
`["recirculation_indices"]`, `["water_indices"]` and `["zone_action_indices"]`
rather than assuming offsets. A policy that hardcodes the layout looks like it
works and quietly drives the wrong actuator.

And **the zero action is not the off action.** Zero is the middle of each
normalised range, so a slot you never write is a half-open damper, not a shut
one. Write every slot you care about, including the ones you want at rest.

### Evaluate your policy

```bash
# One scenario, full 30-day episode
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1

# All 30 scenarios
python -m smart_buildings.evaluate --policies transfer

# Smoke test: one day, fast, NOT comparable to the baselines
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1 --steps 288
```

The `--steps` default is 8640, the full 30-day episode, which is the length
`baseline_returns.json` was run at. Pass a shorter horizon only for a smoke
test: short horizons skip eco-setback periods and flatter schedule-aware
policies. Never compare returns taken at different step counts — a shorter
episode is less negative, so a weaker policy can look better.

This writes `smart_buildings/results/<building>/<weather>/<policy>/summary.json`
(plus charts and time series) for every scenario.

## Generating more training data

Building generation is procedural, so you can sample as many additional
buildings and scenarios as you like during development (the held-out evaluation
buildings come from the same generator and ranges).

```bash
# Sample new buildings from seeds 500-509 as YAML + PDF previews. Seeds whose
# floor plan has a zone below 20 m2 are skipped and listed at the end.
python -m smart_buildings.run_floor_generator --start-seed 500 --count 10

# Turn buildings × weather strips into runnable scenarios
python -m smart_buildings.run_scenario_generator \
    --buildings building_0500 building_0501 --weathers fairbanks_1 phoenix_6

# Inspect / plot a generated scenario
python -m smart_buildings.run_environment --building building_0500 --weather fairbanks_1
python -m smart_buildings.run_scenario_generator --plot building_0500 fairbanks_1
```

Naming `--buildings` or `--weathers` takes the **cross product** of the two
lists. Running `run_scenario_generator` with no arguments instead rebuilds the
30 shipped pairs from `training_set.yaml`.

Two things to know about what you generate:

- **Construction.** Each generated building gets its own `materials:` block,
  drawn the same way the shipped six were: six envelope properties sampled
  independently and stratified across the batch. See
  `smart_control/utils/materials.py` for the ranges and the reasoning. Pass
  `--no-materials` to fall back to one default construction.
- **Air handler count.** `num_ahus` in the YAML is a floor, not the answer. The
  scenario generator raises it to `ceil(zones / 10)`, so the footprint decides
  the count. The default footprint ranges are larger than the shipped six, so
  a generated building can carry more air handlers than any shipped one — and
  cost proportionally more to simulate. Shrink `width` and `height` in the YAML
  if you want buildings sized like the shipped set.

## Reference baselines

`POLICY_MAP` in `evaluate.py` ships five policies besides `transfer`, so you can
see what you are competing against:

| key | what it does |
| --- | --- |
| `bang_bang` | per-air-handler on/off around the comfort band |
| `fixed_setpoint` | one comfort band around the clock, no eco setback |
| `pid` | proportional control, fan pressure scaled by control effort |
| `pid_water` | `pid`, plus modulating reheat and a demand-driven hot water reset |
| `all_off` | never runs any equipment |

Run any of them with `--policies`, e.g. `--policies pid bang_bang`.

The first four are scored alongside your policy as a reference range. `all_off`
is provided so you can see what an unconditioned building costs; it is kept out
of that set because a policy that never runs the plant is not a controller
anyone would write, so it tells you nothing about where a real one stands. See
the comment on `BASELINES` in `score_leaderboard.py`.

There is no learned baseline. Bring your own.

## Scoring

Each scenario reports the policy's **total reward** — the per-step trade-off of
occupant comfort against energy cost and carbon emissions, summed over the
episode.

The leaderboard metric is the **mean absolute error against a target of zero**,
taken over the per-scenario mean per-step reward. **Lower is better.**

The per-step reward is never positive: comfort shortfall, energy cost and carbon
emission are all charges, and nothing is credited. So the absolute value is just
the size of your loss, and zero would mean perfect comfort delivered at no energy
and no carbon cost, which nothing can reach. Treat zero as the ideal and your
score as the distance from it.

The 30 per-scenario values are averaged with equal weight. There is no
per-building or per-weather score: grouping is deliberately avoided, since any
grouping imposes an arbitrary weighting and hides within-group variance.

The baseline returns ship in `baseline_returns.json` at the repo root — the
four baselines run on all 30 shipped training scenarios with 8640-step
(30-day) episodes. They do not enter the metric, which needs no baselines.
`score_leaderboard.py` prints them next to your score as a reference range to
develop against, so you only need to evaluate your own policy. 8640 is the
`--steps` default, so a plain `evaluate` run is already scoreable.
Returns from different episode lengths are not comparable, so scoring is
refused outright if your policy was run at any other step count. Pass
`--baselines self` to read the reference returns from your own results tree
instead, which requires running the four baselines alongside your policy.

The official ranking is computed server-side on Kaggle
(<https://www.kaggle.com/competitions/neurips-2026-smart-buildings/>) over
held-out evaluation buildings, drawn from the same generator and parameter ranges as the shipped
six. Their weather strips are built the same way, from recorded station data,
and none of them is a strip shipped here. So your policy has to transfer to
**buildings and weather it has not seen**, rather than memorize the shipped
set.

## Reference file guide

| File | What it does |
| --- | --- |
| `run_floor_generator.py` | Sample building configs (`building_XXXX.yaml` + PDF preview). |
| `run_scenario_generator.py` | Combine buildings × weather into `training_scenarios/` (`config.gin`); can plot a scenario's floor plan and zone map. |
| `run_environment.py` | Load one scenario, print its action/observation spec and metadata, run a short rollout. |
| `evaluate.py` | Evaluate **your** policy (any key in `POLICY_MAP`) on selected scenarios. |
| `score_leaderboard.py` | Turn a results tree into the single leaderboard number, and print the reference baselines beside it. Reads the shipped `baseline_returns.json` by default; `--baselines self` reads those reference returns from your own tree. |
| `baseline_returns.json` | Baseline `total_reward` per training scenario, at 8640-step episodes. Printed by `score_leaderboard.py` as a reference range; it does not enter the metric. |
| `check_scales.py` | Assert every scenario's reward denominators match the expected `c x K`. |

## Local development and evaluation

Run these commands from `starter-kit` with the project's Python environment.
`training_runs/manifest.json` defines the exact train, validation, and local
holdout scenarios prepared by `prepare_training.py`.

The frozen reference for the thermal/MPC work is
`configs/policies/pid_kp035.json`. It points to a standalone snapshot of the
already-exported PID policy with `kp=0.35`, verified by its SHA-256 hash. Editing
the live PID implementation does not change this reference.

```bash
# Short local smoke test on two train scenarios; this is not a final score.
python -m smart_buildings.run_experiment --split train --steps 288 --scenarios 2 --workers 2 --output training_runs/local_smoke_v1

# Diagnose sensor/action timing on one train scenario before fitting dynamics.
python -m smart_buildings.audit_alignment --output training_runs/alignment_v1

# Full validation: all 15 validation scenarios, 8640 steps per scenario.
python -m smart_buildings.run_experiment --split validation --workers 2 --output training_runs/local_validation_v1
```

The evaluator writes `scores.csv`, `ranking.json`, run fingerprints, progress,
and per-scenario summaries. It measures policy inference separately from
simulator time. Short runs and scenario subsets are restricted to train;
validation and local holdout require complete 8640-step episodes. Every policy
in a comparison must complete exactly the same expected scenarios.

Pass multiple frozen policy JSON files with `--policy` to compare them in one
run. Choose a new output directory whenever code, model artifacts, or inputs
change; completed results are reused only when their fingerprints match.

The alignment audit saves `report.json`, `trace.csv`, and
`diagnostic_trace.npz`. Its physical simulator temperatures are privileged,
diagnostic-only values: they must never be used as deployed policy inputs or
mixed into the normal training dataset. Preserve observation/action history
when preparing thermal-model data, and verify the measured sensor delay first.

Local validation guides development. Kaggle submissions are reserved for
selected candidates after local checks and export parity checks.

### Thermal model and MPC pipeline

The thermal branch uses a shared regularized linear dynamics model and a
small receding-horizon search around the frozen PID. The planner compares
baseline, economy, comfort and preconditioning actions, accounting for the
audited one-step temperature-sensor delay. Models consume public observations,
metadata and history only. Outside weather is held constant within a forecast;
no future weather strip is read at inference.

```bash
# 1. Collect train-only episodes under PID and bounded exploration.
python -m smart_buildings.collect_rollouts --output training_runs/thermal_data_v1 --steps 2016 --scenarios 5 --profiles baseline explore --workers 4

# 2. Fit dynamics and reward-component proxies. Select regularization by
#    holding out whole buildings INSIDE train; competition validation is unused.
python -m smart_buildings.fit_thermal --dataset training_runs/thermal_data_v1 --output training_runs/thermal_v2

# 3. Embed inference source, coefficients and configuration into one policy.
python -m smart_buildings.export_mpc --model training_runs/thermal_v2/model.npz --config configs/mpc.yaml --output training_runs/mpc_v1 --name thermal_mpc

# 4. Smoke-test the EXACT exported artifact beside the frozen PID.
python -m smart_buildings.run_experiment --policy configs/policies/pid_kp035.json training_runs/mpc_v1/policy.json --split train --steps 288 --scenarios 2 --workers 4 --output training_runs/mpc_smoke_v1

# 5. Compare both artifacts on all 15 validation scenarios at full length.
python -m smart_buildings.run_experiment --policy configs/policies/pid_kp035.json training_runs/mpc_v1/policy.json --split validation --workers 4 --output training_runs/mpc_validation_v1
```

Choose fresh output directories when changing code/configuration. Collection
and fitting refuse validation/holdout datasets. Raw collection keeps all
observations and commands; the fitter aligns delayed temperature targets with
the previous command and aligns cost targets with post-action temperatures.
Forecast MAE in the model report is diagnostic, not the competition metric.

The exporter creates `submission_policy.py`, `submission_notebook.ipynb`,
`policy.json` and `export.json`. Weights and configuration are embedded in the
standalone source, so the local runner evaluates the same inference code as
the notebook. Per-scenario summaries include planner fallback/mode counts and
policy latency. The original PID submission remains the reference until a
candidate demonstrates a better complete local validation score.

### V3 adaptive dynamics and independent AHU control

V3 keeps the V2 shared model as a prior. Optional recursive least squares learns
a small residual model for each zone using only already-revealed temperature
transitions. At observation t the update uses action t-2, accounting for the
audited sensor delay. Simulated MPC forecasts never update the adaptive fit;
resetting a policy clears all episode-specific learning.

Optional local search changes one AHU and its zones at a time. It considers
economy, comfort, preconditioning, rest and assist actions, coordinates the
shared water pump, and limits the number of candidate forecasts per step.
The original planner and frozen V2 artifact retain their existing defaults.

The three configurations `configs/mpc_v3_{adaptive,local,combined}.yaml` isolate
adaptation, local search, and their combination. The experiment driver first
runs a train-only leave-building-out forecast diagnostic, compares all three
exports with V2 on five train scenarios, and confirms a qualified winner on all
15 train scenarios. These are seven-day development runs, not final scores.
With `--validate-winner`, only a candidate passing both train gates runs the
complete 15-scenario, 30-day local validation. The driver never submits to Kaggle.

```powershell
.\.venv\Scripts\python.exe -u training_runs\v3_round\run_v3.py --workers 4 --validate-winner

# In a second terminal, monitor the existing job without starting another run.
powershell -ExecutionPolicy Bypass -File .\training_runs\v3_round\watch_progress.ps1
```

Progress and logs are under `training_runs/v3_round`. Train results go to
`training_runs/mpc_v3_train_screen` and `training_runs/mpc_v3_train_confirmation`;
qualified validation results go to `training_runs/mpc_validation_v3`.
V2 remains the validated reference until a complete comparison supports V3.

## V4 architecture experiments

Run from `starter-kit` with the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -u .\run_mpc_v4.py --workers 4

# A second terminal only observes the existing run.
.\.venv\Scripts\python.exe .\run_mpc_v4.py --watch
```

The driver verifies the frozen Public30 Fast control, fits bounded Ridge models
on the same 60 public training rollouts with equal building weights, and freezes
seven independent ablations. Existing Fast source, weights and notebook stay
unchanged.

| Variant | Change relative to Fast |
| --- | --- |
| `water` | Demand-based shared water coordination |
| `state` | Global and local candidates use the same delay-corrected state |
| `planner` | Both planner changes |
| `cost` | Constrained reward-component coefficients only |
| `thermal` | Constrained thermal prior only |
| `physical` | Both constrained model parts and both planner changes |
| `guarded` | Physical variant plus a causal per-zone RLS confidence gate |

Smoke checks cover two training scenarios for 288 steps and are execution
checks only. Every policy then runs all 15 generated validation scenarios for
8,640 steps each. Selection requires zero fallbacks and the mean of per-scenario
mean/P95 inference latency at most 1.25 times Fast. Reports include paired
building/climate results. Fast and the selected policy then run the existing
10 local holdout scenarios; if Fast wins, only Fast is run there. Those weather
strips were inspected in earlier experiments, so this is an additional local
check, not a pristine unseen-weather holdout. No Kaggle submission is made.

Results and logs are in `training_runs/mpc_v4_round`. Completed full episodes
can be reused when resuming the same protocol. Incomplete episodes restart.
Keep simulator/evaluator code, dependencies and inputs unchanged during a run;
the frozen policy bundle pins inference separately from the runtime fingerprint.
The evaluator stores exact reward components, action changes and aggregated
causal one-step prediction errors without recomputing reward. Constrained
prior stability checks concern HVAC-off temperature contrast only, not the
stability of the entire adaptive controller. Gateway runtime remains a separate
release check.

## V5 zone-control experiments

Two standalone candidates replace the mean-AHU feedback restriction:

- `zone_v5_demand`: per-zone PI requests, hysteresis, anti-windup and a shared
  demand allocator that can activate every needed AHU. The allocator minimizes
  feasible pressure for its airflow target and coordinates reheat/hot water.
- `zone_v5_adaptive`: the same allocator with a four-parameter model and
  disturbance estimate per zone, learned causally online. A short inverse
  forecast chooses heat requests; PI remains the backup during model warm-up
  or when identification lacks confidence. No offline fitted model is required.

Room area, AHU capacity and coil Kv are engineering priors where the public
metadata omits them. Commanded tank temperature is not treated as immediately
available hot water. Only public metadata, sensor history and applied actions
are used; models reset for every episode.

```powershell
.\.venv\Scripts\python.exe .\run_zone_v5.py --workers 1

# Observe the existing job in a second terminal.
.\.venv\Scripts\python.exe .\run_zone_v5.py --watch
```

The driver waits for V4 holdout to finish and release its lock. It also waits
when Windows commit headroom is below 6 GiB per worker, available RAM below
1.5 GiB, or free disk space below 2 GiB on C / 5 GiB on the workspace drive.
Temporary and compilation caches are directed to `.cache/zone_v5` on D; Windows
still manages its own pagefile separately.

Six new execution smoke episodes cover three TRAIN scenarios for 864 steps.
The two candidates then run 30 new full validation episodes. The existing 15
Fast reference episodes are verified against their original signatures, frozen
inputs, simulator and dependency identity, and reused without rewriting or
rerunning them. Reports include matched scores, climate/building regressions,
reward components and descriptive inference timings. The driver does not use
holdout scores to tune V5 or submit anything to Kaggle.

Artifacts and progress are under `training_runs/zone_v5_round`. Offline
`verify_zone_v5.py` checks frozen/live parity and the 9-AHU counterexample; its
report is diagnostic only and must not be interpreted as a simulator score.

## License / attribution

Apache License 2.0 (see `LICENSE`). Builds on Google's open-source Smart
Buildings Simulator; see `NOTICE`.
