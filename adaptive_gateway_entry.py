"""Official Policy wrapper and local-only gateway smoke; no package downloads."""

import importlib
import json
import os
from pathlib import Path
import platform
import time


CAP_ENV = "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"


def policy_wrapper(controller_class, sdk):
    class MyPolicy(sdk.Policy):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self.controller = controller_class(building_meta_data, action_spec)

        def get_action(self, obs):
            return self.controller.get_action(obs)
    return MyPolicy


def run_offline_gateway(controller_class, sdk, competition_root, policy_sha,
                        smoke_only=False, local_steps=48, output=Path("/kaggle/working"),
                        policy_class=None):
    rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None
    if rerun:
        # The official gateway evaluates every full hidden episode in its own
        # container. No local smoke setting is applied during competition reruns.
        os.environ.pop(CAP_ENV, None)
        print("ADAPTIVE_GATEWAY_RELEASE=2 | MODE=COMPETITION_RERUN", flush=True)
        return sdk.SmartBuildingsInferenceServer(policy_class or policy_wrapper(controller_class, sdk)).run()
    print("ADAPTIVE_GATEWAY_RELEASE=2 | MODE=LOCAL_PUBLIC_CHECK", flush=True)
    if competition_root is None or not (Path(competition_root) / "smart_buildings/evaluation_scenarios").is_dir():
        raise RuntimeError("Add the official competition Dataset containing smart_buildings/evaluation_scenarios")
    gateway = importlib.import_module("gateway")
    if getattr(gateway, "MAX_STEPS_ENV_VAR", None) != CAP_ENV:
        raise RuntimeError("Attached gateway does not expose the documented local smoke cap; "
                           "stopping rather than starting an unbounded draft run")
    if not 1 <= local_steps <= 8640:
        raise ValueError("local_steps must be between 1 and 8640")
    previous = os.environ.get(CAP_ENV)
    started = time.perf_counter()
    try:
        os.environ[CAP_ENV] = str(local_steps)
        server = sdk.SmartBuildingsInferenceServer(policy_class or policy_wrapper(controller_class, sdk))
        server.run(competition_data_folder=str(competition_root))
    finally:
        if previous is None:
            os.environ.pop(CAP_ENV, None)
        else:
            os.environ[CAP_ENV] = previous
    import numpy as np
    report = {"gateway_smoke_completed": True, "policy_source_sha256": policy_sha,
              "gateway_release": 2, "notebook_purpose": "gateway_smoke" if smoke_only else "submission_draft",
              "local_steps_per_scenario": local_steps, "full_hidden_run_verified": False,
              "python": platform.python_version(), "numpy": np.__version__,
              "elapsed_seconds": time.perf_counter() - started,
              "note": "Short public-data gateway compatibility check; its score is not a full-episode benchmark."}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "adaptive_gateway_smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GATEWAY SMOKE PASSED. Full hidden scoring has not been run.", flush=True)
    return report
