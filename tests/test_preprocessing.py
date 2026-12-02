import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.dataset import (  # noqa: E402
    CLASSES,
    IngredientDataset,
    create_data_loaders,
    save_preprocessed_preview,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.image_root = self.root / "raw"
        self.image_root.mkdir()

        bgr_image = np.zeros((32, 48, 3), dtype=np.uint8)
        bgr_image[:, :] = (0, 0, 255)
        success, encoded = cv2.imencode(".png", bgr_image)
        self.assertTrue(success)
        (self.image_root / "countertop.png").write_bytes(encoded.tobytes())

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_manifest(self, path, image="countertop.png"):
        target = [0] * len(CLASSES)
        target[0] = 1
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["image", "labels", "split", "target"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "image": image,
                    "labels": "tomato",
                    "split": "test",
                    "target": json.dumps(target),
                }
            )

    def test_cv2_rgb_resize_normalization_and_target_shapes(self):
        manifest = self.root / "test.csv"
        self.write_manifest(manifest)
        dataset = IngredientDataset(manifest, self.image_root)

        image, target = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 224, 224))
        self.assertEqual(tuple(target.shape), (12,))
        self.assertEqual(target[0].item(), 1.0)
        self.assertTrue(torch.all(target[1:] == 0))
        expected_red_pixel = torch.tensor(
            [
                (1.0 - 0.485) / 0.229,
                (0.0 - 0.456) / 0.224,
                (0.0 - 0.406) / 0.225,
            ]
        )
        self.assertTrue(torch.allclose(image[:, 112, 112], expected_red_pixel, atol=0.02))

    def test_augmentation_and_loader_batch_shapes(self):
        manifest = self.root / "train.csv"
        self.write_manifest(manifest)
        dataset = IngredientDataset(manifest, self.image_root, augment=True)
        image, target = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 224, 224))
        self.assertEqual(tuple(target.shape), (12,))

        processed = self.root / "processed"
        processed.mkdir()
        for split in ("train", "validation", "test"):
            self.write_manifest(processed / f"{split}.csv")
        loaders = create_data_loaders(
            processed,
            self.image_root,
            batch_size=1,
            seed=19,
        )
        images, labels = next(iter(loaders["train"]))
        self.assertEqual(tuple(images.shape), (1, 3, 224, 224))
        self.assertEqual(tuple(labels.shape), (1, 12))

    def test_preprocessed_preview_is_written(self):
        manifest = self.root / "test.csv"
        self.write_manifest(manifest)
        dataset = IngredientDataset(manifest, self.image_root)
        preview = save_preprocessed_preview(dataset, self.root / "preview.png")
        self.assertTrue(preview.is_file())


if __name__ == "__main__":
    unittest.main()
