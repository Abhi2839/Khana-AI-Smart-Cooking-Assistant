import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.model import MobileNetV2MultiLabel, MultilabelMetricAccumulator  # noqa: E402


class ModelTests(unittest.TestCase):
    def test_mobilenet_head_freezing_loss_and_probabilities(self):
        model = MobileNetV2MultiLabel(pretrained=False)
        model.eval()

        self.assertTrue(
            all(
                not parameter.requires_grad
                for layer in model.network.features[:-2]
                for parameter in layer.parameters()
            )
        )
        self.assertTrue(
            all(
                parameter.requires_grad
                for layer in model.network.features[-2:]
                for parameter in layer.parameters()
            )
        )

        images = torch.zeros(1, 3, 224, 224)
        with torch.inference_mode():
            logits = model(images)
            probabilities = model.predict_probabilities(images)
        targets = torch.zeros(1, 12)

        self.assertEqual(tuple(logits.shape), (1, 12))
        self.assertEqual(tuple(probabilities.shape), (1, 12))
        self.assertTrue(torch.all((probabilities >= 0) & (probabilities <= 1)))
        self.assertTrue(torch.isfinite(nn.BCEWithLogitsLoss()(logits, targets)))

    def test_multilabel_metrics_include_per_class_scores(self):
        logits = torch.full((2, 12), -10.0)
        targets = torch.zeros((2, 12))
        logits[:, 0] = 10.0
        targets[:, 0] = 1.0
        accumulator = MultilabelMetricAccumulator()
        accumulator.update(logits, targets)

        metrics = accumulator.compute()

        self.assertAlmostEqual(metrics["precision"], 1 / 12)
        self.assertAlmostEqual(metrics["recall"], 1 / 12)
        self.assertAlmostEqual(metrics["f1"], 1 / 12)
        self.assertEqual(metrics["per_class"]["tomato"]["precision"], 1.0)
        self.assertEqual(metrics["per_class"]["tomato"]["recall"], 1.0)
        self.assertEqual(metrics["per_class"]["tomato"]["f1"], 1.0)
        self.assertEqual(len(metrics["per_class"]), 12)

    def test_metrics_can_report_only_supported_classes(self):
        logits = torch.full((1, 12), -10.0)
        targets = torch.zeros((1, 12))
        logits[0, 0] = 10.0
        logits[0, 2] = 10.0
        targets[0, 0] = 1.0
        accumulator = MultilabelMetricAccumulator(
            class_names=("tomato", "onion")
        )
        accumulator.update(logits, targets)

        metrics = accumulator.compute()

        self.assertEqual(set(metrics["per_class"]), {"tomato", "onion"})
        self.assertEqual(metrics["per_class"]["tomato"]["f1"], 1.0)
        self.assertEqual(metrics["per_class"]["onion"]["f1"], 0.0)
        self.assertAlmostEqual(metrics["label_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["exact_match_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
