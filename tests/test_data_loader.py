"""Tests for the dataset loading/balancing logic in data_loader.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import generate_synthetic_dataset


class DataLoaderTests(unittest.TestCase):
    def test_synthetic_dataset_has_expected_shape_and_label_column(self):
        df = generate_synthetic_dataset(n_samples=500)
        self.assertEqual(len(df), 500)
        self.assertIn("Label", df.columns)  # generator uses the stripped column name
        self.assertGreater(df["Label"].nunique(), 1)

    def test_synthetic_dataset_contains_some_missing_values(self):
        # The synthetic generator deliberately injects NaN/inf to mimic real
        # noisy data, which preprocess_data() is responsible for cleaning up.
        df = generate_synthetic_dataset(n_samples=2000)
        numeric = df.select_dtypes(include="number")
        self.assertGreater(int(numeric.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
