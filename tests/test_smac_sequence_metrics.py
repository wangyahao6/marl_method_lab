"""Deterministic checks of the ACC / BWT / FWT definitions used by the SMACSequence driver."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers/continual"))

from smac_sequence_metrics import mean_or_none, retention_row, win_rate  # noqa: E402


class RetentionMetricTest(unittest.TestCase):
    def test_three_stage_sequence_matches_hand_computed_values(self):
        # Stage 0 trains A, stage 1 B, stage 2 C.
        # before[B] / before[C] are the next-unseen evaluations at the previous
        # stage end; initial[*] is the untrained model.
        latest = {"A": 0.9}
        row, latest = retention_row(phase=1, task="B", start=100, t_env=200,
                                    win_rates={"A": 0.7, "B": 0.8},
                                    latest=latest, before={"B": 0.3}, initial={"B": 0.1})
        self.assertEqual(row["acc_percent"], 100.0 * (0.7 + 0.8) / 2)
        self.assertAlmostEqual(row["bwt_pp"], 100.0 * (0.7 - 0.9))
        self.assertAlmostEqual(row["fwt_pp"], 100.0 * (0.3 - 0.1))
        self.assertEqual(latest, {"A": 0.9, "B": 0.8})

        row, latest = retention_row(phase=2, task="C", start=200, t_env=300,
                                    win_rates={"A": 0.6, "B": 0.7, "C": 0.8},
                                    latest=latest, before={"B": 0.3, "C": 0.25},
                                    initial={"B": 0.1, "C": 0.05})
        self.assertAlmostEqual(row["acc_percent"], 100.0 * (0.6 + 0.7 + 0.8) / 3)
        # BWT is relative to each old task's own most recent stage end.
        self.assertAlmostEqual(row["bwt_pp"], 100.0 * ((0.6 - 0.9) + (0.7 - 0.8)) / 2)
        # FWT covers only tasks first seen after stage 0.
        self.assertAlmostEqual(row["fwt_pp"], 100.0 * ((0.3 - 0.1) + (0.25 - 0.05)) / 2)
        self.assertEqual(latest, {"A": 0.9, "B": 0.8, "C": 0.8})

    def test_first_stage_has_no_bwt_or_fwt(self):
        row, latest = retention_row(phase=0, task="A", start=0, t_env=100,
                                    win_rates={"A": 0.5}, latest={}, before={}, initial={})
        self.assertEqual(row["acc_percent"], 50.0)
        self.assertIsNone(row["bwt_pp"])
        self.assertIsNone(row["fwt_pp"])
        self.assertEqual(latest, {"A": 0.5})

    def test_metrics_are_task_weighted_and_budget_independent(self):
        win_rates = {"A": 0.2, "B": 0.9}
        first, _ = retention_row(phase=1, task="B", start=0, t_env=10, win_rates=win_rates,
                                 latest={"A": 0.2}, before={}, initial={})
        later, _ = retention_row(phase=1, task="B", start=900, t_env=1000, win_rates=win_rates,
                                 latest={"A": 0.2}, before={}, initial={})
        self.assertEqual(first["acc_percent"], later["acc_percent"])
        self.assertAlmostEqual(first["acc_percent"], 55.0)  # two tasks weigh equally

    def test_missing_win_rate_is_rejected_instead_of_skipped(self):
        with self.assertRaises(ValueError):
            retention_row(phase=1, task="B", start=0, t_env=1,
                          win_rates={"A": None, "B": 0.4}, latest={"A": 0.5},
                          before={}, initial={})

    def test_helpers(self):
        self.assertEqual(win_rate(3, 0), None)
        self.assertEqual(win_rate(3, 4), 0.75)
        self.assertEqual(mean_or_none([]), None)
        self.assertEqual(mean_or_none([1.0, 2.0]), 1.5)
        self.assertAlmostEqual(mean_or_none([0.5, 0.5, 0.5]), 0.5)


if __name__ == "__main__":
    unittest.main()