import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.train import _missing_training_classes, train_model  # noqa: E402


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 12)

    def forward(self, images):
        return self.linear(images.flatten(start_dim=1))


class TrainingTests(unittest.TestCase):
    def test_training_coverage_reports_unrepresented_output_classes(self):
        missing = _missing_training_classes(
            [{"labels": "tomato|onion"}, {"labels": "green peas"}]
        )

        self.assertEqual(
            missing,
            [
                "potato",
                "carrot",
                "cucumber",
                "apple",
                "banana",
                "lemon",
                "chickpeas",
                "kidney beans",
                "capsicum",
            ],
        )

    def test_validation_training_and_best_checkpoint(self):
        images = torch.rand(6, 3, 1, 1)
        targets = torch.zeros(6, 12)
        targets[:, 0] = 1
        targets[:, 2] = 1
        loader = DataLoader(TensorDataset(images, targets), batch_size=2)
        model = TinyClassifier()

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "best.pt"
            history = train_model(
                model,
                loader,
                loader,
                checkpoint,
                epochs=2,
                patience=2,
                device="cpu",
                active_classes=("tomato", "onion"),
            )
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

        self.assertGreaterEqual(len(history), 1)
        self.assertIn("loss", history[0]["train"])
        self.assertIn("per_class", history[0]["validation"])
        self.assertIn("model_state_dict", saved)
        self.assertEqual(saved["class_to_index"]["tomato"], 0)
        self.assertEqual(saved["supported_classes"], ["tomato", "onion"])
        self.assertEqual(set(history[0]["validation"]["per_class"]), {"tomato", "onion"})


if __name__ == "__main__":
    unittest.main()
