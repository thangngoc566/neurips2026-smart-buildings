"""Reproduce the V6 validation breakdown. Does not read holdout results."""
from collections import Counter
import json
from statistics import mean

from run_hybrid_v6 import BASELINE, HYBRIDS, JOB, ROOT, FULL_STEPS, choose_validation, read
from run_zone_v5 import completed_rows, component_means

ENERGY = HYBRIDS[0]
TEAM = "team_v2_ngot_f933c94"
V5_KAGGLE = .01872  # user-reported Version 7
FAST_KAGGLE = .03741  # user-reported Fast
OUT = ROOT / "training_runs/v7_analysis"


def compare(rows):
    groups = {}
    for row in rows:
        key = (row["building"], row["weather"])
        groups.setdefault(key, {})[row["policy"]] = row
    if len(groups) != 15 or len(rows) != 60 or any(
            set(group) != {BASELINE, *HYBRIDS, TEAM} for group in groups.values()):
        raise ValueError("Expected complete pairs for all four controllers")

    def summary(cases):
        vs = {k: mean(g[k]["score"] for g in cases) for k in (BASELINE, *HYBRIDS, TEAM)}
        return dict(n=len(cases), scores=vs,
            team_beats_energy=sum(g[TEAM]["score"] < g[ENERGY]["score"] for g in cases),
            energy_beats_v5=sum(g[ENERGY]["score"] < g[BASELINE]["score"] for g in cases),
            energy_components=component_means([g[ENERGY] for g in cases]),
            team_components=component_means([g[TEAM] for g in cases]),
            retrospective_best_whole_episode=mean(min(x["score"] for x in g.values()) for g in cases),
            relative_projection=V5_KAGGLE * vs[ENERGY]/vs[BASELINE])

    all_cases = summary(list(groups.values()))
    by_weather = {w: summary([v for (_, name), v in groups.items() if name == w])
                  for w in sorted({k[1] for k in groups})}
    by_building = {b: summary([v for (name, _), v in groups.items() if name == b])
                   for b in sorted({k[0] for k in groups})}
    a = all_cases["scores"][ENERGY]
    b = all_cases["scores"][BASELINE]
    comp = all_cases["energy_components"]
    energy = comp["energy_cost"] + comp["carbon_emission"]
    active = [g[ENERGY]["policy_diagnostics"] for g in groups.values()]
    counts = Counter()
    for d in active:
        counts.update(d["energy_choice_counts"])
    if sum(counts.values()) != 15 * FULL_STEPS or set(counts) != {"baseline","flow","balanced","capacity"}:
        raise ValueError("Incomplete choice counts")
    # Occupied and pre-start are disjoint, so even if every such step ran
    # the allocator the remaining searches must have been outside both.
    extra = sum(max(0, d["energy_searches"] - d["occupied_steps"] - d["prestart_steps"]) for d in active)
    targets = {}
    for target in (.016, .015, .014, .012, .010, .008):
        local = target * b / V5_KAGGLE
        targets[str(target)] = dict(local_if_relative_transfer=local,
            required_reduction_vs_energy=1-local/a,
            required_cost_carbon_cut_if_comfort_fixed=(a-local)/energy)
    return dict(validation=all_cases, by_weather=by_weather, by_building=by_building,
        energy_vs_v5_gain_from_comfort=(component_means([g[BASELINE] for g in groups.values()])["comfort_regret"]
                                       - comp["comfort_regret"])/(b-a),
        retrospective_whole_episode_cut=1-all_cases["retrospective_best_whole_episode"]/a,
        energy_share=energy/a, observed_choices=counts,
        steps_per_controller=sum(counts.values()), allocation_searches=sum(d["energy_searches"] for d in active),
        min_searches_neither_occupied_nor_prestart=extra,
        cold_pair_score_share=sum(v["n"] * v["scores"][ENERGY] for w,v in by_weather.items()
                                  if w.startswith(("denver_", "fairbanks_")))/(15*a),
        projection=dict(v5_kaggle=V5_KAGGLE, v6_relative=V5_KAGGLE*a/b, v6_additive=V5_KAGGLE+a-b,
            v6_half_relative_gain=V5_KAGGLE*(1+a/b)/2,
            v6_if_no_gain=V5_KAGGLE,
            scenarios_by_additional_fractional_reduction={str(p):V5_KAGGLE*a/b*(1-p) for p in (.05,.10,.15,.20,.30)},
            targets=targets),
        limits="Only three validation buildings and one window per city. Extrapolations, not intervals. "
               "Retrospective minima use outcomes and cannot be deployed. Search counts are not metered energy.")


def main():
    artifacts = [ROOT / a["artifact_path"] for a in read(JOB/"protocol.json")["artifacts"]]
    _, rows = completed_rows(JOB/"validation", ROOT, JOB/"manifest.json", artifacts, "validation", FULL_STEPS)
    selection = choose_validation(rows)
    if selection != read(JOB/"comparison.json") or selection["selected_policy"] != ENERGY:
        raise ValueError("Validation comparison differs from frozen V6")
    result = compare(rows)
    history = read(ROOT/"training_runs/kaggle_v5_analysis/final_validation_analysis.json")
    old = {row["policy"]: row["score"] for row in history["ranking"]}
    if abs(old[BASELINE] - result["validation"]["scores"][BASELINE]) > 1.e-10:
        raise ValueError("Historical V5 baseline differs")
    result["prior_transfer"] = {"fast_local": old["thermal_mpc_public30_fast"], "fast_kaggle": FAST_KAGGLE,
        "v5_if_scaled_from_fast": FAST_KAGGLE*old[BASELINE]/old["thermal_mpc_public30_fast"],
        "v5_actual_kaggle": V5_KAGGLE}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"score_options.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if not k.startswith("by_")}, indent=2))
    for key in ("by_building", "by_weather"):
        for group, detail in result[key].items():
            print(group, detail["team_beats_energy"], detail["relative_projection"])


if __name__ == "__main__":
    main()
