import unittest
from study import evaluate
import pandas as pd

class Text(unittest.TestCase):
    def test_review_overlap(self):
        with self.assertRaises(ValueError):
            evaluate(pd.DataFrame({'text_raw':['Test',' test '],'label_source':[0,1]}))

    def test_predictions(self):
        rows = pd.DataFrame({'text_raw':[('good ' if i%2 else 'bad ')+str(i) for i in range(20)],
                             'label_source':[0,1]*10})
        self.assertEqual(evaluate(rows)['tfidf']['macro_f1'],1.0)
