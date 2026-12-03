import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from src.descriptors.texture.extract_texture_features import baseline_settings, export_texture_features
from src.preprocessing.baseline import baseline_preprocessing


class TextureExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.raw = root / 'raw'
        self.manifests = root / 'manifests'
        self.output = root / 'texture'
        (self.raw / 'images').mkdir(parents=True)
        self.manifests.mkdir()
        self.rows = {'train': [('Zebra_fixture', 36), ('Abyssinian_fixture', 0)],
                     'val': [('Bengal_fixture', 1)], 'test': [('Birman_fixture', 2)]}
        for split, rows in self.rows.items():
            with (self.manifests / f'{split}.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['image_id', 'image_relative_path', 'label'])
                for image_id, label in rows:
                    relative_path = f'images/{image_id}.png'
                    Image.new('RGB', (7, 9), (label, 10, 20)).save(self.raw / relative_path)
                    writer.writerow([image_id, relative_path, label])

    def export(self):
        return export_texture_features(
            self.raw, self.output, tuple(self.rows),
            lambda image: baseline_preprocessing(image, size=64),
            baseline_settings(64), manifest_dir=self.manifests,
        )

    def test_output_rows_dictionary_and_timings(self):
        self.assertEqual(self.export(), self.output)
        for method, width in (('lbp', 50), ('glcm', 40)):
            directory = self.output / method
            for split, rows in self.rows.items():
                features = np.load(directory / f'{split}_features.npy', allow_pickle=False)
                labels = np.load(directory / f'{split}_labels.npy', allow_pickle=False)
                ids = np.load(directory / f'{split}_ids.npy', allow_pickle=False)
                self.assertEqual(features.shape, (len(rows), width))
                self.assertEqual(features.dtype, np.float32)
                self.assertTrue(np.isfinite(features).all())
                self.assertEqual(list(zip(ids.tolist(), labels.tolist())), rows)
            columns = json.loads((directory / 'feature_dictionary.json').read_text(encoding='utf-8'))
            self.assertEqual([column['index'] for column in columns], list(range(width)))
            self.assertEqual(len({column['name'] for column in columns}), width)
            self.assertTrue(all(column['resolution'] == [64, 64] for column in columns))
            with (directory / 'timing.csv').open(encoding='utf-8', newline='') as stream:
                timings = list(csv.DictReader(stream))
            self.assertEqual([row['split'] for row in timings], list(self.rows))
            self.assertTrue(all(float(row['descriptor_seconds']) >= 0 for row in timings))
        with self.assertRaises(FileExistsError):
            self.export()

    def test_missing_image_does_not_publish_incomplete_package(self):
        (self.raw / 'images' / 'Birman_fixture.png').unlink()
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse(self.output.exists())
