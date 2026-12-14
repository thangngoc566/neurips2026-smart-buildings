"""Locate the competition SDK using only files already attached to Kaggle."""

import importlib
from pathlib import Path
import os
import sys


def load_official_sdk(inputs=Path("/kaggle/input")):
    inputs = Path(inputs)
    roots = sorted({p.parent.parent.resolve() for p in inputs.rglob("smart_buildings_inference_server.py")
                    if p.parent.name == "kaggle_evaluation"})
    if len(roots) > 1:
        raise RuntimeError("Attach one official Smart Buildings competition Dataset; multiple SDK copies found")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = roots[0] if roots else None
    if root is not None:
        for path in (root, root / "kaggle_evaluation"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
    try:
        sdk = importlib.import_module("kaggle_evaluation.smart_buildings_inference_server")
    except ModuleNotFoundError as error:
        raise RuntimeError("Competition SDK/dependency is unavailable. Add the official competition Dataset "
                           "and use its notebook environment with Internet OFF. "
                           f"Missing module: {error.name}") from error
    if root is None:
        candidate = Path(sdk.__file__).resolve().parent.parent
        if (candidate / "smart_buildings").is_dir():
            root = candidate
        else:
            data_roots = sorted({p.parent.parent.resolve() for p in inputs.rglob("evaluation_scenarios")
                                 if p.parent.name == "smart_buildings"})
            if len(data_roots) == 1:
                root = data_roots[0]
    return sdk, root
