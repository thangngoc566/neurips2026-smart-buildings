"""Paste this entire file into the Kaggle notebook's environment-setup cell."""

from pathlib import Path
import os
import subprocess
import sys

if "prepare_project" not in globals():
    from kaggle_bootstrap import prepare_project

WORKING = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = prepare_project(WORKING, INPUT)
REQUIREMENTS = ROOT / "kaggle_requirements.txt"
if not REQUIREMENTS.is_file():
    raise RuntimeError(f"Missing requirements after package preparation: {REQUIREMENTS}")
print("Requirements:", REQUIREMENTS)
UV_DIR = Path("/tmp/sb-uv-0.9.18")
UV = UV_DIR / "bin/uv"
ENV = Path("/tmp/sb-env-py31210")
PYTHON = ENV / "bin/python"

env = os.environ.copy()
env.pop("UV_SYSTEM_PYTHON", None)
env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           MPLBACKEND="Agg", UV_PYTHON_INSTALL_DIR="/tmp/sb-python",
           UV_PYTHON_BIN_DIR="/tmp/sb-python-bin", UV_NO_CONFIG="1")

# uv is a standalone tool; bootstrap it using the notebook's current Python.
if not UV.is_file():
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
                    "--no-deps", "--target", str(UV_DIR), "uv==0.9.18"],
                   check=True, env=env)

# uv downloads the pinned interpreter when it is not already available.
if not PYTHON.is_file():
    subprocess.run([str(UV), "venv", "--no-cache", "--managed-python",
                    "--python", "3.12.10", str(ENV)], check=True, env=env)

version = subprocess.check_output(
    [str(PYTHON), "-c", "import platform; print(platform.python_version())"],
    text=True, env=env).strip()
if version != "3.12.10":
    raise RuntimeError(f"Wrong environment interpreter: {version}; expected 3.12.10")

subprocess.run([str(UV), "pip", "install", "--no-cache", "--python", str(PYTHON),
                "-r", str(REQUIREMENTS)], cwd=ROOT, check=True, env=env)
subprocess.run([str(PYTHON), "-u", str(ROOT / "run_kaggle_experiments.py"), "--check"],
               cwd=ROOT, check=True, env=env)
print("Simulation Python:", PYTHON, "| version:", version)
