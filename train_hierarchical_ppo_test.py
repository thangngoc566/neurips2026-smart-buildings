"""Regression checks for worker scenario transitions and checkpoint resume.

The lifecycle helper is compiled from the trainer's AST so tests do not need
to import or start the simulator, generate scenarios, or spawn worker pools.
"""
import ast
import gc
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


def worker_factory(episode_type, preroll=12):
    tree = ast.parse((ROOT / "train_hierarchical_ppo.py").read_text(encoding="utf-8"))
    worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_worker_process_loop")
    helper = next(n for n in worker.body if isinstance(n, ast.FunctionDef)
                  and n.name == "get_or_advance_ep")
    factory = ast.parse("""
def make_worker():
    ep = None
    q_idx = 0
    queue = ["scenario_a", "scenario_b", "scenario_c"]
    hidden_dim = 96
    w_path = None
    weather_state_dict = None
""").body[0]
    factory.body += [helper, ast.Return(value=ast.Name(id=helper.name, ctx=ast.Load()))]
    future = ast.parse("from __future__ import annotations").body
    module = ast.fix_missing_locations(ast.Module(body=future + [factory], type_ignores=[]))
    scope = {"HierarchicalWorkerEpisode": episode_type, "gc": gc, "preroll_steps": preroll}
    exec(compile(module, "worker_lifecycle_from_trainer", "exec"), scope)
    return scope["make_worker"]()


class WorkerTransitionTest(unittest.TestCase):
    def setUp(self):
        self.created = []
        self.events = []
        created, events = self.created, self.events

        class Environment:
            def __init__(self, name):
                self.name = name
                self.closes = 0

            def close(self):
                self.closes += 1
                events.append(("close", self.name))

        class Episode:
            def __init__(self, scenario, **kwargs):
                self.name = scenario
                self.env = Environment(scenario)
                self.prerolls = []
                self.rls_state = [0.]
                self.hidden_state = [0.]
                created.append(self)
                events.append(("create", scenario))

            def preroll(self, steps):
                self.prerolls.append(steps)

        self.episode_type = Episode
        self.next = worker_factory(Episode)

    def test_pending_rollout_keeps_the_same_episode(self):
        first = self.next()
        first.rls_state[0] = 7.
        self.assertIs(self.next(), first)
        self.assertEqual(first.rls_state, [7.])
        self.assertEqual(first.env.closes, 0)
        self.assertEqual(len(self.created), 1)

    def test_transition_closes_old_environment_before_loading_next(self):
        first = self.next()
        second = self.next(force_next=True)
        self.assertEqual(first.env.closes, 1)
        self.assertEqual(second.env.closes, 0)
        self.assertEqual(self.events, [("create", "scenario_a"), ("close", "scenario_a"),
                                       ("create", "scenario_b")])

    def test_queue_wraps_across_twenty_scenarios(self):
        episodes = [self.next()]
        for _ in range(19):
            episodes.append(self.next(force_next=True))
        self.assertEqual([e.name for e in episodes],
                         [["scenario_a", "scenario_b", "scenario_c"][i % 3] for i in range(20)])
        self.assertTrue(all(e.env.closes == 1 for e in episodes[:-1]))
        self.assertEqual(episodes[-1].env.closes, 0)

    def test_worker_stagger_is_applied_only_to_first_scenario(self):
        self.next()
        for _ in range(5):
            self.next(force_next=True)
        self.assertEqual([e.prerolls for e in self.created], [[12], [], [], [], [], []])

    def test_new_building_resets_adaptive_and_recurrent_states(self):
        first = self.next()
        first.rls_state[0] = 5.
        first.hidden_state[0] = 9.
        second = self.next(force_next=True)
        self.assertEqual(second.rls_state, [0.])
        self.assertEqual(second.hidden_state, [0.])

    def test_zero_preroll_and_forced_first_initialisation(self):
        get_episode = worker_factory(self.episode_type, preroll=0)
        self.assertEqual(get_episode(force_next=True).prerolls, [])
        self.assertEqual(get_episode(force_next=True).name, "scenario_b")


class CheckpointResumeTest(unittest.TestCase):
    def test_supplied_checkpoint_restores_model_optimizer_and_can_update(self):
        import torch
        import torch.nn as nn
        import numpy as np
        from typing import Any

        path = Path(os.environ.get("SB_V6_TEST_CHECKPOINT",
                                   ROOT.parent / "hierarchical_gnn_latest_fixed.pt"))
        if not path.is_file():
            self.skipTest("Set SB_V6_TEST_CHECKPOINT to a v6 training checkpoint")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(payload["version"], "6.0")
        self.assertGreater(payload["iter"], 0)
        source = ast.parse((ROOT / "kaggle_submit_v6.py").read_text(encoding="utf-8"))
        dims = {"GLOBAL_DIM", "AHU_DIM", "ZONE_DIM", "H_GLOBAL_DIM", "H_AHU_DIM",
                "H_ZONE_DIM", "H_CRITIC_RAW_DIM"}
        nodes = []
        for node in source.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in dims:
                    nodes.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in ("_mlp", "HierarchicalGNN"):
                nodes.append(node)
        trainer = ast.parse((ROOT / "train_hierarchical_ppo.py").read_text(encoding="utf-8"))
        nodes.append(next(n for n in trainer.body if isinstance(n, ast.FunctionDef)
                          and n.name == "build_optimizer"))
        scope = {"torch": torch, "nn": nn, "np": np, "Any": Any}
        future = ast.parse("from __future__ import annotations").body
        exec(compile(ast.Module(body=future + nodes, type_ignores=[]), "v6_resume_definitions", "exec"), scope)
        model = scope["HierarchicalGNN"](hidden_dim=payload["hidden_dim"])
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer = scope["build_optimizer"](model, lr=1.5e-4)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, payload["model_state_dict"][name]))
        old_steps = {p: int(state["step"]) for p, state in optimizer.state.items() if "step" in state}
        self.assertTrue(old_steps)
        optimizer.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.grad = torch.full_like(p, 1e-6)
        optimizer.step()
        for parameter, old in old_steps.items():
            self.assertEqual(int(optimizer.state[parameter]["step"]), old + 1)
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
