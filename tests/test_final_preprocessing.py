import unittest
import numpy as np
from src.preprocessing.final import RECIPES, prepare_selected
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.median_filter import median_filter
from src.descriptors.color.color_descriptor import color_descriptor

class FinalPreprocessingTests(unittest.TestCase):
    def test_c07(self):
        rgb=np.random.default_rng(42).integers(0,256,(37,53,3),dtype=np.uint8)
        np.testing.assert_array_equal(prepare_selected(rgb,RECIPES['C07']),baseline_preprocessing(rgb,size=96))
    def test_c21(self):
        rgb=np.random.default_rng(42).integers(0,256,(37,53,3),dtype=np.uint8)
        np.testing.assert_array_equal(prepare_selected(rgb,RECIPES['C21']),median_filter(baseline_preprocessing(rgb,size=64),kernel_size=3))
    def test_descriptor(self):
        rgb=np.random.default_rng(42).integers(0,256,(37,53,3),dtype=np.uint8)
        for config in RECIPES.values():
            v=color_descriptor(prepare_selected(rgb,config)); self.assertEqual(v.shape,(88,)); self.assertTrue(np.isfinite(v).all())
    def test_unknown(self):
        with self.assertRaises(ValueError): prepare_selected(np.zeros((3,3,3),np.uint8),{'id':'C99'})
