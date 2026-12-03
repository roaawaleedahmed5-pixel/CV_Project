import unittest
import numpy as np
from src.descriptors.color.color_descriptor import color_descriptor, bounded_rgb, channel_statistics

class SignedColorTests(unittest.TestCase):
    def test_fixed_mapping(self):
        z = np.array([-9,-3,0,3,9], dtype=np.float32)
        np.testing.assert_array_equal(bounded_rgb(z), [0,0,.5,1,1])

    def test_signed_statistics_and_histograms(self):
        z = np.array([[[-4,0,4],[4,-4,0]]], dtype=np.float32)
        original = z.copy()
        v = color_descriptor(z)
        self.assertEqual(v.shape,(88,))
        self.assertEqual(v.dtype,np.float32)
        self.assertTrue(np.isfinite(v).all())
        for i in range(3):
            np.testing.assert_allclose(v[4*i:4*i+4],channel_statistics(z[:,:,i]),atol=1e-6)
        h = v[24:].reshape(4,16)
        np.testing.assert_allclose(h.sum(axis=1),1)
        np.testing.assert_array_equal(h[0,[0,15]],[.5,.5])
        np.testing.assert_array_equal(z,original)

    def test_constant_normalized(self):
        v=color_descriptor(np.zeros((8,8,3),dtype=np.float32))
        np.testing.assert_array_equal(v[:12],0)
        np.testing.assert_allclose(v[12:24].reshape(3,4)[:,0],[0,0,.5])
        np.testing.assert_allclose(v[24:].reshape(4,16).sum(axis=1),1)

    def test_nonfinite(self):
        for x in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                color_descriptor(np.full((3,3,3),x,dtype=np.float32))

if __name__=='__main__': unittest.main()
