"""Prepare repeatable train, validation and local holdout scenario splits."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict

import yaml

from smart_buildings.smart_control.utils.config_generator import generate_config
from smart_buildings.smart_control.utils.materials import draw_materials
from smart_buildings.smart_control.utils.scenario_generator import (
    check_zone_floor_areas,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "configs/training.yaml"
RUNS = ROOT / "training_runs"
MANIFEST = RUNS / "manifest.json"
SHIPPED_MANIFEST = ROOT / "smart_buildings/training_set.yaml"
SHIPPED_SCENARIOS = ROOT / "smart_buildings/training_scenarios"
BUILDINGS = ROOT / "smart_buildings/buildings"
WEATHER = ROOT / "smart_buildings/weather"
EPISODE_DAYS = 30
SCENARIO_FILES = ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy")


class Scenario(TypedDict):
    building: str
    weather: str
    config_dir: str  # A POSIX path relative to the starter-kit root.


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shipped_splits(plan: dict[str, Any]) -> dict[str, list[Scenario]]:
    train = set(plan["train_buildings"])
    validation = set(plan["validation_buildings"])
    pairs = read_yaml(SHIPPED_MANIFEST)["scenarios"]
    if train & validation or train | validation != {pair["building"] for pair in pairs}:
        raise ValueError("Train and validation must partition the shipped buildings.")

    splits: dict[str, list[Scenario]] = {"train": [], "validation": [], "holdout": []}
    for pair in pairs:
        building, weather = pair["building"], pair["weather"]
        split = "train" if building in train else "validation"
        splits[split].append(
            {
                "building": building,
                "weather": weather,
                "config_dir": relative_path(SHIPPED_SCENARIOS / building / weather),
            }
        )
    return splits


def holdout_buildings(
    settings: dict[str, Any], used_seeds: set[int]
) -> list[dict[str, Any]]:
    geometry = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in settings["geometry"].items()
    }
    count = len(settings["weather"])
    start_seed = settings["start_seed"]
    result = []
    for seed in range(start_seed, start_seed + settings["seed_attempts"]):
        if seed in used_seeds:
            continue
        config = generate_config(
            name=f"building_holdout_{seed:04d}",
            seed=seed,
            num_days_in_episode=EPISODE_DAYS,
            **geometry,
        )
        try:
            check_zone_floor_areas(scenario_config_from_dict(config))
        except ValueError as exc:
            print(f"Skipping holdout seed {seed}: {exc}")
            continue
        result.append(config)
        if len(result) == count:
            break

    if len(result) != count:
        raise ValueError(f"Found {len(result)} valid holdout buildings, expected {count}.")

    materials = draw_materials(random.Random(settings["materials_seed"]), count)
    for config, envelope in zip(result, materials, strict=True):
        config["materials"] = envelope
    return result


def check_weather_splits(splits: dict[str, list[Scenario]]) -> set[Path]:
    """Ensure the same station has no overlapping replay windows."""
    inputs: set[Path] = set()
    windows: dict[Path, list[tuple[datetime, str]]] = defaultdict(list)
    for scenarios in splits.values():
        for scenario in scenarios:
            name = scenario["weather"]
            preset_path = WEATHER / f"{name}.yaml"
            preset = read_yaml(preset_path)
            station_path = (WEATHER / preset["weather_csv"]).resolve()
            start = datetime.fromisoformat(str(preset["start_timestamp"]))
            windows[station_path].append((start, name))
            inputs.update((preset_path, station_path))

    episode = timedelta(days=EPISODE_DAYS)
    for station_windows in windows.values():
        ordered = sorted(station_windows)
        for (previous, left), (current, right) in zip(ordered, ordered[1:]):
            if current < previous + episode:
                raise ValueError(f"Overlapping weather windows: {left}, {right}.")
    return inputs


def write_holdout_scenario(
    building_path: Path, scenario: Scenario, *, output_base: Path = RUNS / "scenarios"
) -> dict[str, Any]:
    config = load_scenario_from_parts(
        str(building_path),
        str(WEATHER / f"{scenario['weather']}.yaml"),
        output_base_dir=relative_path(output_base),
    )
    config.write_metrics_dir = False
    generated = generate_scenario_from_config(config)
    gin_path = ROOT / generated["gin_config_path"]
    if os.sep == "\\":
        # The shared generator inserts native path strings into gin. Gin parses
        # backslashes as escapes, so keep new scenario paths portable.
        contents = gin_path.read_text(encoding="utf-8")
        path_fields = (
            "weather_csv_path =",
            "floor_plan_filepath =",
            "zone_map_filepath =",
        )
        lines = [
            line.replace("\\", "/") if line.startswith(path_fields) else line
            for line in contents.splitlines(keepends=True)
        ]
        gin_path.write_text("".join(lines), encoding="utf-8")
    return generated


def verify_manifest(manifest: dict[str, Any]) -> None:
    for name, sha256 in manifest["input_hashes"].items():
        path = ROOT / name
        if not path.is_file() or file_hash(path) != sha256:
            raise ValueError(f"Prepared input differs from the manifest: {name}")


def main() -> None:
    os.chdir(ROOT)
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        verify_manifest(manifest)
        print(f"Verified existing {relative_path(MANIFEST)}")
        return

    plan = read_yaml(PLAN)
    splits = shipped_splits(plan)
    building_paths = {
        BUILDINGS / f"{scenario['building']}.yaml"
        for name in ("train", "validation")
        for scenario in splits[name]
    }
    seeds = {int(read_yaml(path)["seed"]) for path in building_paths}
    generated_buildings = holdout_buildings(plan["holdout"], seeds)
    for building, strips in zip(
        generated_buildings, plan["holdout"]["weather"], strict=True
    ):
        for weather in strips:
            name = building["name"]
            splits["holdout"].append(
                {
                    "building": name,
                    "weather": weather,
                    "config_dir": relative_path(RUNS / "scenarios" / name / weather),
                }
            )
    inputs = {PLAN, SHIPPED_MANIFEST} | building_paths | check_weather_splits(splits)

    inputs_dir = RUNS / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for building in generated_buildings:
        path = inputs_dir / f"{building['name']}.yaml"
        path.write_text(yaml.safe_dump(building, sort_keys=False), encoding="utf-8")
        inputs.add(path)
        for scenario in splits["holdout"]:
            if scenario["building"] == building["name"]:
                write_holdout_scenario(path, scenario)

    for scenarios in splits.values():
        for scenario in scenarios:
            inputs.update(ROOT / scenario["config_dir"] / name for name in SCENARIO_FILES)
    manifest = {
        "version": 1,
        **splits,
        "holdout_seeds": [building["seed"] for building in generated_buildings],
        "rounds": plan["rounds"],
        "input_hashes": {relative_path(path): file_hash(path) for path in sorted(inputs)},
    }
    pending = MANIFEST.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(MANIFEST)
    for split, scenarios in splits.items():
        print(f"{split}: {len(scenarios)} scenarios")
    print(f"Prepared {relative_path(MANIFEST)}")


if __name__ == "__main__":
    main()
