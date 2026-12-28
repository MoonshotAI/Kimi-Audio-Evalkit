import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almeval.datasets.ds_asr import LibriSpeech
from almeval.metrics.wer import compute_wer


class WordErrorRateTests(unittest.TestCase):
    def test_empty_reference_still_counts_insertions(self):
        for position in (0, 6):
            refs = ["one"] * 6
            preds = refs.copy()
            refs.insert(position, "...")
            preds.insert(position, "word")
            with self.subTest(position=position):
                rate, details = compute_wer(refs, preds, "en", return_details=True)
                self.assertAlmostEqual(rate, 1 / 6)
                self.assertEqual(details[position], 1)

    def test_asr_dump_with_no_reference_words(self):
        rows = [
            {"subset": "empty", "answer": "...", "prediction": "word"},
            {"subset": "valid", "answer": "good day", "prediction": "good"},
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "results.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with patch("almeval.datasets.base.ConfigManager.get_dataset_path", return_value=str(path)):
                dataset = LibriSpeech()
            metrics = dataset.evaluate_asr_from_file(str(path), dump_judge=True)
            self.assertIsNone(metrics["empty"]["wer"])
            self.assertEqual(metrics["valid"]["wer"], 50.0)
            json.dumps(metrics, allow_nan=False)
            output = path.with_name("results_wer_details.jsonl")
            details = [json.loads(line)["wer_details"] for line in output.read_text().splitlines()]
            self.assertEqual(details, [1, 1])
