import unittest

import numpy as np

from src.semantic.paired import merge, overlap


class PairedTests(unittest.TestCase):
    rule = dict(label=1, min_score=.5, min_probability=.5, grid=[4, 4])

    def test_inclusive_filter_union_and_alignment(self):
        detections = dict(masks=np.array([[[.5, 0], [0, 0]], [[0, 0], [0, .8]],
                                         [[1, 1], [1, 1]], [[1, 1], [1, 1]]]),
                          scores=np.array([.5, .8, .49, .99]), labels=np.array([1, 1, 1, 2]),
                          boxes=np.tile([0, 0, 2, 2], (4, 1)))
        pred, count = merge(detections, self.rule, (2, 2))
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(pred, np.kron(np.eye(2), np.ones((2, 2))))
        with self.assertRaises(ValueError):
            merge(detections, self.rule, (3, 2))

    def test_empty_detection(self):
        detections = dict(masks=np.empty((0, 3, 2)), boxes=np.empty((0, 4)),
                          scores=np.empty(0), labels=np.empty(0))
        pred, count = merge(detections, self.rule, (2, 3))
        self.assertEqual(count, 0)
        self.assertFalse(pred.any())
        self.assertEqual(overlap(np.ones_like(pred), pred, "nonpet"), (0, 0, None))

    def test_border(self):
        y = np.array([0, 2, 1])
        pred = np.array([True, True, False])
        self.assertEqual(overlap(y, pred, "nonpet"), (1, 2, .5))
        self.assertEqual(overlap(y, pred, "ignore"), (1, 1, 1.))

    def test_end_to_end_with_synthetic_detector(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from src.semantic import paired, report, bundle
        from src.semantic.data import save, digest, resize_mask
        from src.semantic.metrics import confusion, scores

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector = root / "member3"
            for folder in (detector, root/"trimaps", root/"pet_masks"):
                folder.mkdir()
            rule = dict(self.rule, grid=[256, 256], border="nonpet", example_indices_zero_based=[0])
            save(root/"before_test.json", dict(protocol=rule))
            ids = root/"test_ids.txt"
            ids.write_text("fixture\n")
            mask = Image.fromarray(np.array([[1, 2], [3, 1]], np.uint8))
            mask.save(root/"source.png")
            y = resize_mask(mask)
            cm = confusion(y, y)
            save(root/"test.json", dict(confusion=cm.tolist(), checkpoint_sha256="b"*64,
                                         test_ids_sha256=digest(ids), **scores(cm)))
            Image.fromarray(y).save(root/"trimaps/fixture.png")
            Image.fromarray((y == 0).astype(np.uint8)*255).save(root/"pet_masks/fixture.png")
            batch = np.zeros((1, 256, 256, 4), np.uint8)
            batch[0, ..., 3] = y
            np.save(root/"test.npy", batch)
            save(detector/"settings.json", dict(protocol=rule, confirmed=True,
                 checkpoint_sha256="a"*64, test_ids_sha256=digest(ids), target_border="nonpet",
                 nms_iou=.5, score_floor=.2, detections_per_image=1, image_transform="identity",
                 mask_transform="identity"))
            np.savez(detector/"fixture.npz", masks=np.array([[[1., 0.], [1., 0.]]]),
                     labels=np.array([1]), scores=np.array([.95]), boxes=np.array([[0., 0., 1., 2.]]))
            record = dict(image_id="fixture", trimap_relative_path="source.png",
                          image_relative_path="photo.png")
            Image.new("RGB", (2, 2)).save(root/"photo.png")
            with patch.multiple(paired, OUT=root, RAW=root, MANIFEST=root, CACHE=root), \
                    patch.object(paired, "rows", return_value=[record]), \
                    patch.object(report, "OUT", root), contextlib.redirect_stdout(io.StringIO()):
                paired.compare(detector)
                summary = paired.read_json(root/"paired_summary.json")
                self.assertEqual(summary["semantic"]["pooled_iou"], 1)
                self.assertEqual(summary["instance"]["pooled_iou"], 1/3)
                self.assertTrue((root/"paired_examples.png").exists())
                # Simulate a teammate with just the tracked bundle and raw dataset.
                bundle.build(root, ["fixture"], "b"*64)
                (root/"test.npy").unlink()
                (root/"trimaps/fixture.png").unlink()
                (root/"pet_masks/fixture.png").unlink()
                paired.compare(detector, root/"comparison")
                fresh = paired.read_json(root/"comparison/paired_summary.json")
                self.assertEqual(fresh, summary)
                self.assertTrue((root/"comparison/paired_examples.png").is_file())
                with self.assertRaisesRegex(ValueError, "order or checkpoint"):
                    bundle.read_predictions(root, ["wrong"], "b"*64)
                with self.assertRaisesRegex(ValueError, "order or checkpoint"):
                    bundle.read_predictions(root, ["fixture"], "c"*64)
                (detector/"fixture.npz").unlink()
                with self.assertRaisesRegex(ValueError, "one NPZ"):
                    paired.compare(detector)
