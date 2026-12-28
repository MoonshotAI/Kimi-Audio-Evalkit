import json
import unittest

import pandas as pd

from almeval.datasets.base import AudioBaseDataset


class JudgeAccuracyTests(unittest.TestCase):
    def test_failed_requests_stay_in_details_but_out_of_accuracy(self):
        rows = pd.DataFrame({"id": [10, 20, 30, 40]})
        votes = [(2, None), (1, "No"), (0, "Reason\nYes"), (3, "")]
        metrics, details = AudioBaseDataset.collect_acc(votes, rows)
        self.assertEqual(metrics, {"acc": 50.0, "valid": 2, "total": 4, "correct": 1})
        self.assertEqual(details[0], {"id": 30, "judge_result": None})

    def test_all_invalid_has_no_accuracy(self):
        rows = pd.DataFrame({"id": [10, 20]})
        metrics, _ = AudioBaseDataset.collect_acc([(0, None), (1, "unavailable")], rows)
        self.assertEqual(metrics, {"acc": None, "valid": 0, "total": 2, "correct": 0})
        json.dumps(metrics, allow_nan=False)
