import unittest
from unittest.mock import patch

import numpy as np

from aggregation import DawidSkene
from diagnostics import disagreement_group
from experiment import run_experiment


class AssessorDiagnosticsTests(unittest.TestCase):
    def test_assessor_report_keeps_source_rows_and_separates_ties(self) -> None:
        weak = [[0.55, 0.45], [0.45, 0.55]]
        strong = [[0.9, 0.1], [0.1, 0.9]]
        neutral = [[0.5, 0.5], [0.5, 0.5]]
        model = DawidSkene(
            np.array([0.5, 0.5]), np.array([weak, strong, weak, neutral]), 1
        )
        votes = np.array(
            [
                [0, 0, 0, -1],
                [1, 0, 1, -1],
                [-1, 1, -1, 0],
                [1, 1, 1, -1],
                [0, 1, 0, -1],
                [1, 1, 1, 1],
            ]
        )
        gold = np.array([0, 0, 1, 1, 0, 1])
        split = (np.array([0, 3]), np.array([1, 2, 4, 5]))
        original = votes.copy()
        with (
            patch("experiment.split_tasks", return_value=split),
            patch("experiment.fit_dawid_skene", return_value=model),
        ):
            report = run_experiment(votes, gold)["dawid_skene_diagnostics"]
        np.testing.assert_array_equal(votes, original)

        strict = report["strict_majority"]
        self.assertEqual([c["rte_csv_row"] for c in strict["cases"]], [2, 5])
        self.assertEqual(
            (strict["count"], strict["gains"], strict["losses"]), (2, 1, 1)
        )
        self.assertEqual(strict["participating_workers"], 3)
        case = strict["cases"][0]
        self.assertEqual(case["vote_counts"], [1, 2])
        self.assertEqual(
            (case["majority_vote"], case["dawid_skene"], case["expert"]),
            (1, 0, 0),
        )
        self.assertEqual([v["worker_column"] for v in case["votes"]], [1, 2, 3])
        pivotal = [v for v in case["votes"] if v["changes_decision"]]
        self.assertEqual([v["worker_column"] for v in pivotal], [2])
        self.assertAlmostEqual(
            pivotal[0]["p_yes_without_vote"], 0.55**2 / (0.55**2 + 0.45**2)
        )

        (tied,) = report["tied_votes"]["cases"]
        self.assertEqual(tied["rte_csv_row"], 3)
        omitted = tied["votes"][0]
        self.assertEqual(omitted["worker_column"], 2)
        self.assertAlmostEqual(omitted["p_yes_without_vote"], 0.5)
        self.assertEqual(omitted["label_without_vote"], 0)
        self.assertTrue(omitted["changes_decision"])

        profiles = report["worker_profiles"]
        self.assertEqual(profiles["2"]["calibration_votes"], 2)
        self.assertEqual(profiles["2"]["model_confusion"], strong)
        self.assertEqual(profiles["2"]["test_confusion_counts"], [[1, 1], [0, 2]])
        self.assertEqual(profiles["4"]["calibration_votes"], 0)
        self.assertEqual(profiles["4"]["test_confusion_counts"], [[0, 0], [1, 1]])

    def test_a_minority_can_prevail_without_a_single_pivotal_voter(self) -> None:
        weak = [[0.51, 0.49], [0.49, 0.51]]
        strong = [[0.95, 0.05], [0.05, 0.95]]
        model = DawidSkene(
            np.array([0.5, 0.5]), np.array([weak] * 3 + [strong] * 2), 1
        )
        votes, gold = np.array([[1, 1, 1, 0, 0]]), np.array([0])
        group = disagreement_group(model, votes, gold, np.array([0]))
        self.assertEqual(group["gains"], 1)
        self.assertEqual(group["cases_changed_by_one_removal"], 0)
        empty = disagreement_group(model, votes, gold, np.array([], dtype=int))
        self.assertEqual(empty["cases"], [])
        self.assertEqual(empty["participating_workers"], 0)


if __name__ == "__main__":
    unittest.main()
