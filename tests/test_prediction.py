import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.model import MobileNetV2MultiLabel  # noqa: E402
from khana_ai.prediction import IngredientPredictor, InvalidImageError  # noqa: E402
from khana_ai.prepare_dataset import CLASSES, CLASS_TO_INDEX  # noqa: E402


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary_directory.name)
        checkpoint = cls.root / "random_smoke_test.pt"
        model = MobileNetV2MultiLabel(pretrained=False)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_index": CLASS_TO_INDEX,
            },
            checkpoint,
        )
        cls.predictor = IngredientPredictor(checkpoint, threshold=0.0, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.temporary_directory.cleanup()

    def test_multiple_unseen_path_and_opencv_images_on_cpu(self):
        outputs = []
        for index in range(3):
            image = np.zeros((90 + index, 120 + index, 3), dtype=np.uint8)
            image[:, :, index] = 80 + index * 50
            image_path = self.root / f"unseen_{index}.png"
            self.assertTrue(cv2.imwrite(str(image_path), image))

            path_result = self.predictor.predict(image_path)
            array_result = self.predictor.predict(image)
            outputs.extend([path_result, array_result])

        for output in outputs:
            names = [entry["name"] for entry in output["ingredients"]]
            self.assertEqual(len(names), len(CLASSES))
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(
                all(0.0 <= entry["confidence"] <= 100.0 for entry in output["ingredients"])
            )
        self.assertEqual(self.predictor.device.type, "cpu")

    def test_configurable_threshold_and_all_class_scores(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        all_scores = self.predictor.predict_all(image)
        self.assertEqual(set(all_scores), set(CLASSES))
        self.assertEqual(len(self.predictor.predict(image, threshold=0.0)["ingredients"]), 12)
        self.assertEqual(self.predictor.predict(image, threshold=1.0)["ingredients"], [])
        with self.assertRaises(ValueError):
            self.predictor.predict(image, threshold=1.1)

    def test_partial_checkpoint_only_returns_supported_ingredient_classes(self):
        checkpoint = self.root / "partial_model.pt"
        torch.save(
            {
                "model_state_dict": self.predictor.model.state_dict(),
                "class_to_index": CLASS_TO_INDEX,
                "supported_classes": ["tomato", "onion"],
            },
            checkpoint,
        )
        predictor = IngredientPredictor(checkpoint, threshold=0.0, device="cpu")
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        self.assertEqual(predictor.supported_classes, ("tomato", "onion"))
        self.assertEqual(set(predictor.predict_all(image)), {"tomato", "onion"})
        self.assertEqual(
            {item["name"] for item in predictor.predict(image)["ingredients"]},
            {"tomato", "onion"},
        )

    def test_invalid_images_raise_clear_errors(self):
        with self.assertRaises(FileNotFoundError):
            self.predictor.predict(self.root / "missing.png")
        with self.assertRaises(InvalidImageError):
            self.predictor.predict(np.empty((0, 0, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
