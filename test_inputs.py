import unittest


class InputChecks(unittest.TestCase):
    def test_fractional_labels(self):
        import pandas as pd
        from study import evaluate
        frame = pd.DataFrame({"label_source": [0.4, 1.4]*6,
                              "text_raw": [f"record {i}" for i in range(12)]})
        with self.assertRaisesRegex(ValueError, "exactly"):
            evaluate(frame)
