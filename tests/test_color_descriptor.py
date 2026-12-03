import unittest
import numpy as np
from src.descriptors.color.color_descriptor import color_descriptor, channel_statistics, normalized_histogram


class TestColorDescriptor(unittest.TestCase):
    def test_known_moments(self):
        np.testing.assert_allclose(channel_statistics(np.array([0., 1.])), [.5,.5,0.,1.], atol=1e-12)

    def test_constant_channel(self):
        np.testing.assert_allclose(channel_statistics(np.full((3,3), .25)), [.25,0,0,0])

    def test_histogram_endpoints(self):
        np.testing.assert_allclose(normalized_histogram(np.array([0., .25, .5, 1.]), 4), [.25]*4)

    def test_solid_red(self):
        image = np.zeros((8,8,3), dtype=np.uint8)
        image[:,:,0] = 255
        v = color_descriptor(image)
        self.assertEqual(v.shape, (88,))
        self.assertEqual(v.dtype, np.float32)
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[:24].reshape(6,4)[:,0], [1,0,0,0,1,1], atol=1e-6)
        np.testing.assert_allclose(v[:24].reshape(6,4)[:,1:], 0, atol=1e-6)
        expected = np.zeros((4,16)); expected[0,-1]=1; expected[1:,0]=1
        np.testing.assert_allclose(v[24:].reshape(4,16), expected)

    def test_random_image(self):
        image = np.random.default_rng(42).integers(0,256,(17,23,3),dtype=np.uint8)
        original = image.copy()
        v = color_descriptor(image)
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[24:].reshape(4,16).sum(axis=1), 1)
        np.testing.assert_array_equal(v, color_descriptor(image))
        np.testing.assert_array_equal(image, original)

    def test_resolution_and_bins(self):
        for shape in [(1,1,3),(64,64,3),(96,96,3),(128,128,3)]:
            image = np.zeros(shape,dtype=np.uint8)
            for bins in (8,16,32):
                self.assertEqual(color_descriptor(image,bins).shape,(24+4*bins,))

    def test_invalid_input(self):
        for image in (np.zeros((3,3)), np.zeros((3,3,3),dtype=float), np.zeros((0,3,3),dtype=np.uint8)):
            with self.assertRaises(ValueError):
                color_descriptor(image)


if __name__ == '__main__':
    unittest.main()
