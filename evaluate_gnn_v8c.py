"""Paired local simulation of the actual V6 and V8-C notebook policies."""
import argparse
import gc
import hashlib
import os
import random
import statistics

from verify_gnn_separate_submission import h, loaded, np, torch
from package_gnn_v8c import ROOT, JOB, WEIGHTS, V6_NOTEBOOK, NOTEBOOK, DIST, BASE_SHA, digest
from smart_buildings.run_experiment import _create_metadata, _load_environment, run_episode

DATA = ROOT / "smart_buildings/training_scenarios"
PRIOR = ROOT / "training_runs/gnn_rls_diagnostic"


def simulate(cls, scenario, steps):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    path = DATA / scenario
    env = _load_environment(path)
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        policy = cls(_create_metadata(env, path), env.action_spec())
        prefix = hashlib.sha256()
        original = policy.get_action

        def step(obs):
            if policy._step_cnt < 10:
                prefix.update(obs.tobytes())
            return original(obs)

        policy.get_action = step
        stats = run_episode(env, policy, steps, progress_callback=lambda n, seconds:
                            print(scenario, cls.name, n, "/", steps, round(seconds, 1), "s", flush=True))
        stats.update(prefix_sha256=prefix.hexdigest(), diagnostics=policy.diagnostics)
        if policy.diagnostics["rls_updates"] != steps - 2 or policy.diagnostics["fallbacks"]:
            raise ValueError("Unexpected RLS count or fallback")
        if hasattr(policy, "refiner"):
            diag = policy.diagnostics
            if diag["beta_updates"] != steps - 3 or diag["invalid_forecasts"] or diag["max_feedback_k"] > .10:
                raise ValueError("Invalid V8-C diagnostics")
        return stats
    finally:
        env.close()


def prior_result(scenario, steps):
    folder = PRIOR / scenario
    if steps != 576 or not all((folder / name).is_file() for name in ("full.json", "full.npz")):
        return None
    ref = h.read(folder / "full.json")
    if (ref["notebook_sha256"], ref["scenario"], ref["total_steps"], ref["variant"]) != (
            BASE_SHA, scenario, steps, "full"):
        raise ValueError("Cached reference does not match")
    with np.load(folder / "full.npz", allow_pickle=False) as arrays:
        ref["prefix_sha256"] = digest(arrays["observations"][:10].tobytes())
    return ref


def compare(scenario, steps, baseline, candidate, reuse):
    ref = prior_result(scenario, steps) if reuse else None
    cached = ref is not None
    if not cached:
        ref = simulate(baseline, scenario, steps)
        gc.collect()
    trial = simulate(candidate, scenario, steps)
    if ref["prefix_sha256"] != trial["prefix_sha256"]:
        raise ValueError("Unmatched observations during initial warm-up")
    def penalties(row):
        return row["telemetry"]["reward_components"]["weighted_penalty_totals"]
    return dict(scenario=scenario, reused_v6=cached, v6=ref, v8c=trial,
                score_delta=trial["score"] - ref["score"],
                penalty_deltas={k: penalties(trial)[k] - v for k, v in penalties(ref).items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--scenarios", nargs="+", default=["building_train_1/phoenix_5"])
    parser.add_argument("--reuse-v6", action="store_true", help="Use matching 576-step local V6 diagnostics")
    args = parser.parse_args()
    allowed = {p.parent.relative_to(DATA).as_posix() for p in DATA.glob("*/*/config.gin")}
    if not 10 <= args.steps <= 8640 or not set(args.scenarios) <= allowed or len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Use distinct public scenarios and 10 to 8640 steps")
    os.environ["SB_GNN_V6_WEIGHTS_ROOT"] = str(WEIGHTS.parent)
    release = h.read(DIST / "release.json")
    if digest(V6_NOTEBOOK.read_bytes()) != BASE_SHA or digest(NOTEBOOK.read_bytes()) != release["notebook_sha256"]:
        raise ValueError("Unexpected notebook bytes")
    def source(path):
        return "".join(h.read(path)["cells"][2]["source"])
    rows = []
    dest = JOB / "evaluation" / release["notebook_sha256"][:12] / str(args.steps)
    with loaded(source(V6_NOTEBOOK), "_paired_v6") as old, loaded(source(NOTEBOOK), "_paired_v8") as new:
        for scenario in args.scenarios:
            row = compare(scenario, args.steps, old.TransferPolicy, new.TransferPolicy, args.reuse_v6)
            rows.append(row)
            h.save(dest / scenario / "pair.json", row)
            print(scenario, row["v6"]["score"], "->", row["v8c"]["score"], row["v8c"]["diagnostics"], flush=True)
            gc.collect()
    scores = {k: statistics.mean(r[k]["score"] for r in rows) for k in ("v6", "v8c")}
    result = dict(steps=args.steps, scores=scores, scenarios=args.scenarios, seed=0,
                  v6_sha256=BASE_SHA, v8c_sha256=release["notebook_sha256"],
                  improvement_percent=100*(1-scores["v8c"]/scores["v6"]) if scores["v6"] else None,
                  wins=sum(r["score_delta"] < 0 for r in rows),
                  full_validation=False, kaggle_submitted=False)
    h.save(dest / "comparison.json", result)
    print(result)


if __name__ == "__main__":
    main()
