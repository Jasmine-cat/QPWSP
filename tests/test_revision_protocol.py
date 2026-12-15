"""Check the experimental controls and the shared localization protocol."""
import unittest

import numpy as np

from src.evaluation.protocol import localization_error_rate_with_topo
from src.experiments.ablation import VARIANTS, _variant_cfg
from src.experiments.settings import ROOT, load_profile
from src.optimization.runner import _build_train_config


def train_config(optimizers):
    values = next(x["cfg"] for x in optimizers if x["method"] == "A0_gnn")
    return _build_train_config(values, net="Hanoi", method="A0_gnn",
                               seed=0, K_budget=8, route_tag="response")


class RevisionProtocolTests(unittest.TestCase):
    def test_profiles_and_variants(self):
        for profile in ("optimizer_comparison", "objective_comparison", "budget_sensitivity"):
            cfg = train_config(load_profile(ROOT / "configs" / (profile + ".yaml"))["optimizers"])
            self.assertTrue(cfg.use_physics_injection and cfg.use_physics_gate)
        for variant in VARIANTS:
            cfg = train_config(_variant_cfg(variant))
            expected = variant["variant"] not in ("V6", "V8", "V9")
            self.assertEqual((cfg.use_physics_injection, cfg.use_physics_gate), (expected, expected))

    def test_conflicting_legacy_flags(self):
        with self.assertRaisesRegex(ValueError, "Conflicting edge settings"):
            train_config([{"method": "A0_gnn", "cfg": {
                "use_physics_injection": True, "use_physics_gate": False}}])

    def test_unlocalized_case_penalty_and_mask(self):
        r = np.eye(3)[None].copy()
        r[0, :, 1] = 0
        r[0, :, 2] = np.nan
        dist = np.ones((3, 3)) - np.eye(3)
        for layout in ([1, 0, 0], [1, 1, 1]):
            result = localization_error_rate_with_topo(
                layout, r, np.eye(3)[None], dist_junc=dist, valid_scenarios=[[True, True, False]])
            self.assertEqual(result["valid_scenario_count"], 2)
            self.assertEqual(result["unlocalized_count"], 1)
            self.assertEqual(result["success_rate"], 0.5)
            self.assertEqual(result["mrr"], 0.5)
            self.assertEqual(result["topo_err_mat"][0, 1], 3)
            self.assertEqual(result["expected_topo_err_mat"][0, 1], 3)


if __name__ == "__main__":
    unittest.main()
