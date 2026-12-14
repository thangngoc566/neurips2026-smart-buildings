"""Paired local study. Resume with --run. Watch with --watch or --once.

Only train diagnostics and validation. No holdout access for selection,
model replacement, external calls or Kaggle submission.
"""
import argparse
from contextlib import contextmanager
import math
import os
import subprocess
import sys
import time

import run_hybrid_v6 as h
from export_v7_research import (ROOT, JOB, REFERENCE, STRESS, SUITE, V6, TEAM_COMMIT,
                                prepare, coast_policy, online_policy)

BASE = "hybrid_v6_energy"
TEAM = "team_v42_fd7cff9"
THERMAL = "v7_thermal"
COAST = "v7_coast"
ONLINE = "v7_online"
SHORT = 864
FULL = 8640


@contextmanager
def study_settings():
    """Use the memory-limited supervisor in this CLI process only."""
    import hybrid_v6_io_retry as retry
    previous = h.JOB, h.SMOKE_CASES, retry.OUTPUT, os.replace
    try:
        h.JOB, h.SMOKE_CASES = JOB, 4
        retry.OUTPUT, os.replace = JOB, retry.retry_replace
        yield
    finally:
        h.JOB, h.SMOKE_CASES, retry.OUTPUT, os.replace = previous


def reference_rows():
    paths = [ROOT / a["artifact_path"] for a in h.read(REFERENCE / "protocol.json")["artifacts"]]
    run, rows = h.completed_rows(REFERENCE / "validation", ROOT, SUITE, paths, "validation", FULL)
    rows = [r for r in rows if r["policy"] == BASE]
    if len(rows) != 15 or V6 not in paths:
        raise ValueError("Incomplete V6 validation reference")
    return run, rows


def compare(first, second, *others):
    """Join verified runs by scenario, never by order of completion."""
    from smart_buildings.run_experiment import aggregate_results
    control, reference = first
    rows = list(reference)
    for trial, candidates in (second, *others):
        for field in ("split", "steps", "manifest_sha256", "scenario_hashes",
                      "source_fingerprint", "environment_identity"):
            if control[field] != trial[field]:
                raise ValueError(f"Not comparable: {field}")
        rows.extend(candidates)
    names = list(dict.fromkeys(r["policy"] for r in rows))
    n = control["steps"]
    ranking = aggregate_results(rows, control["scenarios"], names, n, BASE)
    results = {}
    grouped = {name: [r for r in rows if r["policy"] == name] for name in names}
    for name, group in grouped.items():
        measured = [r["telemetry"]["reward_components"] for r in group]
        if any(m["weighted_samples"] != n for m in measured):
            raise ValueError("Incomplete component telemetry")
        components = {key: math.fsum(m["weighted_penalty_totals"][key] for m in measured)
                      / (n * len(group)) for key in ("comfort_regret", "energy_cost", "carbon_emission")}
        results[name] = {
            "weighted_mean_penalties": components,
            "vs_v6": h.paired_diagnostics(group, grouped[BASE]),
            "vs_team": h.paired_diagnostics(group, grouped[TEAM]),
            "max_latency_ms": max(r["policy_latency_ms"]["max"] for r in group),
            "scenario_scores": {r["building"] + "/" + r["weather"]: r["score"] for r in group},
        }
    return {"split": control["split"], "steps": n, "ranking": ranking, "details": results}


def validation_notes(report):
    """Show sensitivity to entire buildings and weather groups, not iid steps."""
    if report["split"] != "validation" or report["steps"] != FULL:
        raise ValueError("Full validation required")
    lines = ["# Kết quả validation V7", "",
             "Mỗi bản chạy 15 kịch bản × 8.640 bước. Điểm thấp hơn là tốt hơn. "
             "Các thành phần đã nhân trọng số. Mốc V6 dùng lại kết quả đã kiểm tra.", "",
             "| Bản | Điểm | Tiện nghi | Chi phí | Carbon | Thắng V6 | Thắng TeamV2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["ranking"]:
        name = row["policy"]
        d = report["details"][name]
        c = d["weighted_mean_penalties"]
        lines.append(f"| {name} | {row['score']:.8f} | {c['comfort_regret']:.8f} | "
                     f"{c['energy_cost']:.8f} | {c['carbon_emission']:.8f} | "
                     f"{row['scenarios_better']}/15 | {d['vs_team']['paired']['wins']}/15 |")
    lines += ["", "## Độ ổn định so với TeamV2 v4.2", "",
              "Mỗi lần bỏ một tòa nhà hoặc một nhóm thời tiết rồi tính lại chênh lệch điểm. "
              "Số âm có lợi cho ứng viên. Nếu khoảng này đi qua 0 thì thứ hạng tùy vào nhóm bị bỏ.", "",
              "| Bản | Bỏ từng tòa | Bỏ từng nhóm thời tiết |", "|---|---:|---:|"]
    baseline = report["details"][TEAM]["scenario_scores"]
    for name, detail in report["details"].items():
        if name == TEAM:
            continue
        delta = {k: detail["scenario_scores"][k] - v for k, v in baseline.items()}
        ranges = []
        for index in (0, 1):
            groups = {k: k.split("/")[index].rsplit("_", 1)[0] if index else k.split("/")[0] for k in delta}
            scores = []
            for omit in sorted(set(groups.values())):
                keep = [v for k, v in delta.items() if groups[k] != omit]
                scores.append(math.fsum(keep) / len(keep))
            ranges.append(f"{min(scores):+.8f} đến {max(scores):+.8f}")
        lines.append(f"| {name} | {ranges[0]} | {ranges[1]} |")
    lines += ["", "Tập này đã dùng để so sánh các ứng viên. Cần kiểm tra bản chốt trên "
              "dữ liệu độc lập trước khi kết luận về khả năng tổng quát hóa.", ""]
    return "\n".join(lines)


def shortlist(short):
    # Compare the two modifications independently against the same original.
    # Don't rely on tiny differences in truncated scores for selection.
    scores = {r["policy"]: r["score"] for r in short["ranking"]}
    names = [TEAM, THERMAL]
    if scores[ONLINE] <= scores[BASE]:
        names.append(ONLINE)
    if scores[COAST] <= min(scores[BASE], 1.10 * scores[TEAM]):
        names.append(COAST)
    return names


class ResearchRound(h.Round):
    def stopping(self):
        if (JOB / "STOP").exists():
            raise h.Paused("STOP requested")
        super().stopping()

    def code_identity(self):
        from smart_buildings.policy_artifact import file_hash
        pins = super().code_identity()
        for name in ("export_v7_research.py", "v7_thermal.py", "v7_v6_coast.py", "v7_online.py",
                     "run_v7_research.py", "run_zone_v5.py", "run_mpc_v4.py", "hybrid_v6_io_retry.py"):
            pins["drivers"][name] = file_hash(ROOT / name)
        return pins

    def evaluate(self, phase, artifacts):
        # A watcher or scanner can briefly hold a progress file on Windows.
        # Retry only a sharing error and let the engine verify cached episodes.
        log = h.JOB / (phase + "_engine.log")
        for attempt in range(3):
            offset = log.stat().st_size if log.exists() else 0
            try:
                rows = super().evaluate(phase, artifacts)
                return h.read(h.JOB / phase / "run.json"), rows
            except RuntimeError:
                tail = log.read_bytes()[offset:] if log.exists() else b""
                if attempt == 2 or not any(b"PermissionError: [WinError " + code + b"]" in tail
                                           for code in (b"5", b"32", b"33")):
                    raise
                time.sleep(3)

    def controls(self, team):
        self.phase = "controls"
        folder = JOB / self.phase
        if not (folder / "evaluation.json").exists():
            self.status("running", resources=self.wait_resources())
            subprocess.run([sys.executable, "-X", "utf8", "-u", "run_hybrid_v6_engine.py",
                            "--manifest", str(STRESS), "--policy", str(V6), str(team),
                            "--output", str(folder), "--split", "train", "--steps", str(SHORT),
                            "--workers", str(self.workers)], check=True, cwd=ROOT)
        return h.completed_rows(folder, ROOT, STRESS, [V6, team], "train", SHORT)

    def run(self):
        from smart_buildings.policy_artifact import file_hash, read_policy_artifact
        self.stopping()
        self.status("preparing")
        team, thermal = prepare()
        coast = coast_policy()
        online = online_policy()
        policies = {TEAM: team, THERMAL: thermal, COAST: coast, ONLINE: online}
        self.pins = self.code_identity()
        ref_run, ref_rows = reference_rows()
        h.freeze(JOB / "protocol.json", {
            "identity": self.pins, "team_commit": TEAM_COMMIT,
            "artifacts": [read_policy_artifact(a) for a in [V6, team, thermal, coast, online]],
            "reference_evaluation_sha256": file_hash(REFERENCE / "validation/evaluation.json"),
            "validation_manifest_sha256": file_hash(SUITE), "stress_manifest_sha256": file_hash(STRESS),
            "validation_steps": FULL, "short_steps": SHORT,
            "shortlist": "team + thermal, online if <= V6, coast if <= V6 and <= 110% of team on train diagnostics",
        })
        self.suite = STRESS
        controls = self.controls(team)
        trial = self.evaluate("smoke", [thermal, coast])
        self.phase = "online"
        self.status("running")
        try:
            h.JOB = JOB / "online"
            online_trial = self.evaluate("smoke", [online])
        finally:
            h.JOB = JOB
        short = compare(controls, trial, online_trial)
        h.save(JOB / "stress_comparison.json", short)
        names = shortlist(short)
        h.freeze(JOB / "validation_plan.json", {"policies": names, "reference": BASE,
                 "scenarios": len(ref_rows), "steps": FULL})
        self.suite = SUITE
        full = self.evaluate("validation", [policies[name] for name in names])
        report = compare((ref_run, ref_rows), full)
        h.save(JOB / "comparison.json", report)
        (JOB / "validation_report.md").write_text(validation_notes(report), encoding="utf-8")
        self.phase = "complete"
        self.status("complete", validation_leader=report["ranking"][0], kaggle_submitted=False)


def show():
    status = JOB / "status.json"
    state = h.read(status) if status.exists() else {"phase": "controls", "state": "unknown"}
    phase = state["phase"]
    nested = JOB / "online/status.json"
    if nested.exists() and (phase == "online" or (phase == "smoke" and state["state"] == "complete")):
        if state["state"] not in ("failed", "paused"):
            state = h.read(nested)
            phase = "online/smoke"
    print(time.strftime("%H:%M:%S"), phase, state["state"], "workers", state.get("workers", "?"),
          state.get("error", state.get("reasons", "")), state.get("updated_utc", ""))
    folder = JOB / phase
    if (folder / "run.json").is_file():
        run = h.read(folder / "run.json")
        count = len(run["scenarios"]) * len(run["artifacts"])
        progress = [h.read(p) for p in folder.glob("*/*/*/progress.json")]
        print(f"Episodes {len(list(folder.glob('*/*/*/summary.json')))}/{count}",
              f"steps {sum(p['completed_steps'] for p in progress):,}/{count * run['steps']:,}")
        for p in progress:
            if p["status"] != "complete":
                print(" ", p["policy"], p["building"], p["weather"], p["completed_steps"], p["status"])
        if phase == "validation":
            log = JOB / "validation_engine.log"
            if log.exists():
                completed = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                             if line.startswith("[") and "score=" in line]
                for line in completed[-3:]:
                    print(" ", line)
    for file in ("stress_comparison.json", "comparison.json"):
        if (JOB / file).exists():
            results = h.read(JOB / file)
            print(results["split"], results["steps"], "steps | score | wins vs V6")
            for row in results["ranking"]:
                print(f"  {row['policy']:22} {row['score']:.7f}  {row['scenarios_better']}/{row['scenarios']}")
    return state["state"] in ("failed", "paused") or (phase == "complete" and state["state"] == "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("once", "watch", "run"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.run:
        h.configure()
        with h.file_lock(JOB / "runner.lock"), study_settings():
            trial = ResearchRound(args.workers)
            try:
                trial.run()
            except (h.Paused, KeyboardInterrupt) as exc:
                trial.status("paused", error=str(exc))
            except Exception as exc:
                trial.status("failed", error=f"{type(exc).__name__}: {exc}")
                raise
    else:
        while not show() and args.watch:
            time.sleep(15)


if __name__ == "__main__":
    main()
