"""Load a policy from a small manifest and verify its frozen Python source."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_path(path, project_root=PROJECT_ROOT) -> Path:
    """Resolve an input within the project, without depending on the shell cwd."""
    root = Path(project_root).resolve()
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path is outside the project: {path}")
    return candidate


def verify_assets(assets, project_root=PROJECT_ROOT) -> dict:
    """Fingerprint optional model weights as well as their inference source."""
    if not isinstance(assets, dict):
        raise ValueError("Policy assets must map project-relative paths to SHA-256 hashes")
    verified = {}
    root = Path(project_root).resolve()
    for name, expected in assets.items():
        if not isinstance(name, str) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Every policy asset needs a path and a SHA-256 hash")
        path = project_path(name, root)
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Frozen policy asset changed: {name}")
        verified[path.relative_to(root).as_posix()] = expected
    return verified


def read_policy_artifact(path, project_root=PROJECT_ROOT) -> dict:
    root = Path(project_root).resolve()
    artifact_path = project_path(path, root)
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if artifact.get("schema_version") != 1:
        raise ValueError("Policy artifact must have schema_version=1")
    name = artifact.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Policy name must be a simple filename-safe identifier")
    class_name = artifact.get("class_name", "")
    if not isinstance(class_name, str) or not class_name.isidentifier():
        raise ValueError("Policy artifact must specify a valid class_name")
    source_name = artifact.get("source")
    if not isinstance(source_name, str):
        raise ValueError("Policy artifact must specify its Python source")
    source_path = project_path(source_name, root)
    if source_path.suffix != ".py" or not source_path.is_file():
        raise ValueError(f"Policy source does not exist: {source_name}")
    expected = artifact.get("sha256", "")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Policy artifact must specify a SHA-256 source hash")
    if file_hash(source_path) != expected:
        raise ValueError(f"Frozen policy source changed: {source_name}")
    kwargs = artifact.get("kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("Policy kwargs must be a JSON object")
    assets = verify_assets(artifact.get("assets", {}), root)
    return {
        "schema_version": 1,
        "name": name,
        "source": source_path.relative_to(root).as_posix(),
        "class_name": class_name,
        "sha256": expected,
        "kwargs": kwargs,
        "assets": assets,
        "artifact_path": artifact_path.relative_to(root).as_posix(),
        "artifact_sha256": file_hash(artifact_path),
    }


def instantiate_policy(artifact, metadata, action_spec, project_root=PROJECT_ROOT):
    """Recheck the source before executing it, including inside worker processes."""
    path = project_path(artifact["source"], project_root)
    if file_hash(path) != artifact["sha256"]:
        raise ValueError(f"Frozen policy source changed: {artifact['source']}")
    verify_assets(artifact.get("assets", {}), project_root)
    module_name = f"_frozen_building_policy_{artifact['sha256']}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load policy source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        # Compile the verified bytes instead of trusting a potentially stale pyc.
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        policy_class = getattr(module, artifact["class_name"])
        policy = policy_class(metadata, action_spec, **artifact.get("kwargs", {}))
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    if not callable(getattr(policy, "get_action", None)):
        raise ValueError("Policy must implement get_action(obs)")
    return policy
