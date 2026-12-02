import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.prepare_dataset import (  # noqa: E402
    CLASS_TO_INDEX,
    DatasetError,
    inspect_dataset,
    load_records,
    prepare_dataset,
)


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "raw"
        self.root.mkdir()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_saved_class_mapping_matches_module_mapping(self):
        project_mapping = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "processed"
            / "class_to_index.json"
        )
        self.assertEqual(
            json.loads(project_mapping.read_text(encoding="utf-8")),
            CLASS_TO_INDEX,
        )

    def make_image(self, relative_path):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test image placeholder")
        return path

    def test_class_folders_create_single_label_targets(self):
        self.make_image("tomato/tomato_1.jpg")
        self.make_image("onion/onion_1.png")

        records = load_records(self.root)
        report = inspect_dataset(self.root)

        self.assertEqual(len(records), 2)
        self.assertEqual({record.labels for record in records}, {("tomato",), ("onion",)})
        self.assertEqual(report["multi_label_images"], 0)
        self.assertEqual(report["image_formats"], {".jpg": 1, ".png": 1})

    def test_annotations_create_multilabel_targets_and_split_outputs(self):
        for index in range(8):
            self.make_image(f"images/countertop_{index}.jpg")
        with (self.root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "labels"])
            writer.writerow(["images/countertop_0.jpg", "tomato|onion"])
            for index in range(1, 8):
                writer.writerow([f"images/countertop_{index}.jpg", "green peas"])

        records = load_records(self.root)
        inspection = inspect_dataset(self.root)
        output = Path(self.temporary_directory.name) / "processed"
        report = prepare_dataset(self.root, output, seed=7, preview_count=0)

        self.assertEqual(records[0].labels, ("tomato", "onion"))
        self.assertEqual(inspection["multi_label_images"], 1)
        self.assertEqual(report["class_count"], 12)
        self.assertEqual(sum(report["split_counts"].values()), 8)
        self.assertTrue(
            all(
                report["split_counts"][split] > 0
                for split in ("train", "validation", "test")
            )
        )

        mapping = json.loads((output / "class_to_index.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mapping), 12)
        with (output / "manifest.csv").open("r", encoding="utf-8", newline="") as stream:
            row = next(
                row
                for row in csv.DictReader(stream)
                if row["image"] == "images/countertop_0.jpg"
            )
        target = json.loads(row["target"])
        self.assertEqual(len(target), 12)
        self.assertTrue(all(value in (0, 1) for value in target))
        self.assertEqual(target[mapping["tomato"]], 1)
        self.assertEqual(target[mapping["onion"]], 1)
        self.assertTrue((output / "train.csv").is_file())
        self.assertTrue((output / "validation.csv").is_file())
        self.assertTrue((output / "test.csv").is_file())

    def test_unknown_labels_are_rejected(self):
        self.make_image("images/dish.jpg")
        with (self.root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "labels"])
            writer.writerow(["images/dish.jpg", "tomato soup"])

        with self.assertRaisesRegex(DatasetError, "Unsupported annotation labels"):
            load_records(self.root)

    def test_seed_reproduces_split_assignments(self):
        for index in range(12):
            self.make_image(f"tomato/tomato_{index}.jpg")

        first = Path(self.temporary_directory.name) / "first"
        second = Path(self.temporary_directory.name) / "second"
        prepare_dataset(self.root, first, seed=23, preview_count=0)
        prepare_dataset(self.root, second, seed=23, preview_count=0)

        first_manifest = (first / "manifest.csv").read_text(encoding="utf-8")
        second_manifest = (second / "manifest.csv").read_text(encoding="utf-8")
        self.assertEqual(first_manifest, second_manifest)


if __name__ == "__main__":
    unittest.main()
