import unittest
import numpy as np
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.experiment_configs import CONFIGS, BLOCKED, prepare
from src.experiments.run_color_experiments import dictionary
from src.descriptors.color.color_descriptor import color_descriptor


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(0,256,(37,53,3),dtype=np.uint8)

    def test_baseline_exact(self):
        np.testing.assert_array_equal(prepare(self.image,CONFIGS['C00']), baseline_preprocessing(self.image))

    def test_all_compatible_configs(self):
        original = self.image.copy()
        for key,c in CONFIGS.items():
            with self.subTest(config=key):
                result = prepare(self.image,c)
                self.assertEqual(result.shape,(c.size,c.size,3))
                self.assertEqual(result.dtype,np.float32 if key == 'C06' else np.uint8)
                vec = color_descriptor(result)
                self.assertEqual(vec.shape,(88,))
                self.assertTrue(np.isfinite(vec).all())
                np.testing.assert_allclose(vec[24:].reshape(4,16).sum(axis=1),1,atol=1e-6)
        np.testing.assert_array_equal(self.image,original)

    def test_dictionary(self):
        for c in CONFIGS.values():
            entries = dictionary(c)
            self.assertEqual([e['index'] for e in entries],list(range(88)))
            self.assertTrue(all(e['resolution']==[c.size,c.size] and e['preprocessing']==c.metadata() for e in entries))

    def test_normalisation_enabled(self):
        self.assertNotIn('C06',BLOCKED)
        z = prepare(self.image, CONFIGS['C06'])
        self.assertAlmostEqual(float(z.mean()), 0, places=6)
        self.assertAlmostEqual(float(z.std()), 1, places=6)
        self.assertTrue(np.any(z < 0))


if __name__ == '__main__':
    unittest.main()
