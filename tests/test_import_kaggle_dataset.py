import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.import_kaggle_dataset import (  # noqa: E402
    KaggleDatasetError,
    import_dataset_subset,
)
from khana_ai.prepare_dataset import load_records  # noqa: E402


class KaggleDatasetImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "source"
        self.output = self.root / "imported"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def add_image(self, split, category, name):
        image = self.source / "huggingface" / split / category / name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"image placeholder")

    def test_import_maps_supported_classes_to_existing_single_labels(self):
        self.add_image("Train", "Tomato", "tomato_1.jpg")
        self.add_image("val", "Bell pepper", "pepper_1.jpg")
        self.add_image("Train", "Peas", "peas_1.jpg")
        self.add_image("Train", "Amaranth", "ignored.jpg")

        report = import_dataset_subset(self.source, self.output)
        records = load_records(self.output)
        labels = {record.labels[0] for record in records}

        self.assertEqual(labels, {"tomato", "capsicum", "green peas"})
        self.assertEqual(report["images_per_ingredient"]["capsicum"], 1)
        self.assertEqual(report["ingredients_not_in_source"], ["chickpeas", "kidney beans"])
        self.assertTrue((self.output / "kaggle_dataset_metadata.json").is_file())
        metadata = json.loads(
            (self.output / "kaggle_dataset_metadata.json").read_text(encoding="utf-8")
        )
        self.assertIn("not multi-ingredient", metadata["label_type"])

    def test_import_rejects_empty_or_incompatible_dataset(self):
        self.source.mkdir(parents=True)
        with self.assertRaisesRegex(KaggleDatasetError, "Train/val"):
            import_dataset_subset(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
