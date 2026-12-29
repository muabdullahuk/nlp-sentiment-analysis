"""Check the public aggregate files without opening source records."""
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree


class Report(unittest.TestCase):
    def test_aggregate_consistency(self):
        root = Path(__file__).parent
        report = json.loads((root / "results.json").read_text())
        self.assertTrue(ElementTree.parse(root / "figure.svg").getroot().tag.endswith("}svg"))
        for method in ("count", "tfidf"):
            (tn, fp), (fn, tp) = report[method]["matrix"]
            self.assertEqual(tn + fp + fn + tp, report["reviews"])
            self.assertEqual(tn + fp, fn + tp)
            score = tn / (2*tn + fp + fn) + tp / (2*tp + fp + fn)
            self.assertEqual(round(score, 4), report[method]["macro_f1"])
