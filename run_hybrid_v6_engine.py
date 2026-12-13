"""Run the unchanged signed evaluator with a fresh worker for each episode."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial


if __name__ == "__main__":
    from smart_buildings import run_experiment
    run_experiment.ProcessPoolExecutor = partial(ProcessPoolExecutor, max_tasks_per_child=1)
    run_experiment.main()
