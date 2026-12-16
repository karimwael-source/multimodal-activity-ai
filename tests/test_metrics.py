import unittest
import numpy as np
from activity.metrics import summarize, paired_bootstrap

class MetricContracts(unittest.TestCase):
    def test_known_confusion_macro_scores(self):
        y=np.array([0,0,1,1,2,2]);p=np.eye(3)[[0,1,1,1,2,0]]*.8+.2/3
        m=summarize(y,p,3)
        self.assertAlmostEqual(m['accuracy'],4/6)
        self.assertEqual(m['confusion_matrix'],[[1,1,0],[0,2,0],[1,0,1]])
        self.assertAlmostEqual(m['macro_f1'],(.5+.8+2/3)/3)

    def test_paired_bootstrap_identical_predictions_has_zero_difference(self):
        y=np.tile(np.arange(3),10);pred=np.eye(3)[y]*.9+.1/3
        b=paired_bootstrap(y,pred,pred,3,100,42)
        self.assertEqual(b['macro_f1_difference']['low'],0)
        self.assertEqual(b['macro_f1_difference']['high'],0)

if __name__=='__main__':unittest.main()
