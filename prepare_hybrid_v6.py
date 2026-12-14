"""Prepare a frozen, building-disjoint V6 holdout without changing old data."""

import contextlib
import csv
from datetime import datetime, timedelta
import io
import json
import os
from pathlib import Path
import random
import warnings

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/hybrid_v6_round"


def unused_weather_window(city):
    """Use only hourly rows outside all eight public 30-day replay windows.

    Some cities require a December -> January annual wrap. Those joins are
    generated trajectories, not newly observed 2024 weather; retain a full map.
    """
    import yaml
    folder = ROOT / "smart_buildings/weather"
    presets = [yaml.safe_load(path.read_text(encoding="utf-8"))
               for path in sorted(folder.glob(city + "_[1-8].yaml"))]
    occupied = []
    for item in presets:
        start = datetime.fromisoformat(str(item["start_timestamp"]))
        occupied.append((start - timedelta(hours=1), start + timedelta(days=30, hours=1)))
    chosen = None
    for day in range(365):
        start = datetime(2023, 1, 1, 6) + timedelta(days=day)
        if start.weekday() != 6:
            continue
        target = [start + timedelta(hours=i) for i in range(-1, 30 * 24 + 2)]
        source = [stamp.replace(year=2023) for stamp in target]
        if all(not any(lo <= stamp <= hi for lo, hi in occupied) for stamp in source):
            chosen = (start, target, source)
            break
    if chosen is None:
        raise ValueError(f"No unused circular 30-day weather window for {city}")
    start, target, source = chosen
    raw_path = folder / "csv" / (city + ".csv")
    with raw_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        raw = {row["Time"]: row for row in reader}
    destination = JOB / "data/weather"
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / (city + "_gap.csv")
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=columns)
    writer.writeheader()
    for at, original in zip(target, source):
        row = dict(raw[original.strftime("%Y%m%d-%H%M")])
        row["Time"] = at.strftime("%Y%m%d-%H%M")
        writer.writerow(row)
    files = {csv_path: content.getvalue(),
        destination / (city + "_gap.yaml"): yaml.safe_dump({"name": city + "_gap",
            "weather_csv": os.path.relpath(csv_path, folder).replace("\\", "/"),
            "convection_coefficient": presets[0]["convection_coefficient"],
            "start_timestamp": start.strftime("%Y-%m-%d %H:%M")}, sort_keys=True),
        destination / (city + "_gap_provenance.json"): json.dumps({
            "source_csv": raw_path.relative_to(ROOT).as_posix(),
            "excluded_presets": [item["start_timestamp"] for item in presets],
            "source_hour_overlap_with_eight_presets": 0,
            "annual_wrap_generated_join": any(stamp.year != 2023 for stamp in target),
            "mapping": [{"target": a.isoformat(), "source": b.isoformat()} for a, b in zip(target, source)]
        }, indent=2) + "\n"}
    for path, data in files.items():
        if path.exists() and path.read_text(encoding="utf-8") != data.replace("\r\n", "\n"):
            raise ValueError(f"Prepared weather changed: {path}")
        if not path.exists():
            path.write_text(data, encoding="utf-8", newline="")
    return destination / (city + "_gap.yaml")


def prepare():
    import yaml
    from smart_buildings import run_floor_generator as generator
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas, scenario_config_from_dict,
        load_scenario_from_parts, generate_scenario_from_config,
    )
    from smart_buildings.run_experiment import verify_manifest, write_json
    from smart_buildings.policy_artifact import file_hash

    destination = JOB / "manifest.json"
    if destination.exists():
        manifest = json.loads(destination.read_text(encoding="utf-8"))
        verify_manifest(manifest)
        return destination
    old = json.loads((ROOT / "training_runs/public30_round/manifest.json").read_text(encoding="utf-8"))
    verify_manifest(old)
    cities = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
    weather_paths = [unused_weather_window(city) for city in cities]
    weather = [path.stem for path in weather_paths]

    accepted = []
    for seed in range(1600, 1680):
        cfg = generator.generate_config(name=f"building_hybrid_holdout_{seed:04d}", seed=seed,
                                        building_shape="composite", **generator.DEFAULT_RANGES)
        fp = cfg["floor_plan"]
        # Bound solver memory while retaining a larger-footprint building family.
        if fp["width"] * fp["height"] * fp["num_floors"] > 450000:
            continue
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError:
            continue
        accepted.append(cfg)
        if len(accepted) == 3:
            break
    if len(accepted) != 3:
        raise ValueError("Could not generate three resource-bounded holdout buildings")
    materials = generator.draw_materials(random.Random(20261212), len(accepted))
    configs = JOB / "data/buildings"
    configs.mkdir(parents=True, exist_ok=True)
    created = []
    hashes = dict(old["input_hashes"])
    for cfg, material in zip(accepted, materials):
        cfg["materials"] = material
        path = configs / (cfg["name"] + ".yaml")
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                raise ValueError("Prepared building differs from the frozen generation recipe")
        else:
            path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
        hashes[path.relative_to(ROOT).as_posix()] = file_hash(path)
        for w, weather_path in zip(weather, weather_paths):
            directory = JOB / "data/scenarios" / cfg["name"] / w
            if not (directory / "config.gin").exists():
                settings = load_scenario_from_parts(path.as_posix(),
                    weather_path.as_posix(),
                    output_base_dir=(JOB / "data/scenarios").relative_to(ROOT).as_posix())
                settings.write_metrics_dir = False
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    generate_scenario_from_config(settings)
                gin_path = directory / "config.gin"
                lines = gin_path.read_text(encoding="utf-8").splitlines(keepends=True)
                gin_path.write_text("".join(line.replace("\\", "/") if line.startswith(
                    ("weather_csv_path =", "floor_plan_filepath =", "zone_map_filepath =")) else line
                    for line in lines), encoding="utf-8")
            for file in directory.rglob("*"):
                if file.is_file():
                    hashes[file.relative_to(ROOT).as_posix()] = file_hash(file)
            created.append({"building": cfg["name"], "weather": w,
                            "config_dir": directory.relative_to(ROOT).as_posix()})
    for item in (JOB / "data/weather").glob("*"):
        hashes[item.relative_to(ROOT).as_posix()] = file_hash(item)
    manifest = {"version": 1, "train": old["train"], "validation": old["validation"],
                "holdout": created, "input_hashes": hashes,
                "holdout_generation": {"start_seed": 1600, "materials_seed": 20261212,
                    "building_seeds": [cfg["seed"] for cfg in accepted], "weather_presets": weather,
                    "weather_preset_disjoint_from_v5_splits": True,
                    "source_hour_overlap_with_eight_presets": 0,
                    "some_cities_have_generated_annual_wrap_joins": True,
                    "weather_coverage_limitation": "Unused gaps emphasize winter/mild weather; validation retains hot cases",
                    "max_nominal_floor_cells": 450000,
                    "generator_ranges": generator.DEFAULT_RANGES,
                    "selection_uses_validation_only": True}}
    verify_manifest(manifest)
    write_json(destination, manifest)
    return destination


if __name__ == "__main__":
    print(prepare())
