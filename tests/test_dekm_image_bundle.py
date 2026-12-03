"""Tests for the study bundle that DEKM.py exports for the image datasets."""

import numpy as np
import pytest

from pipeline.study_data import load_dekm_study_bundle
from representation_learning.utils import save_study_bundle


def test_image_bundle_keeps_every_image_and_flattens_pixels(tmp_path):
    pixels = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4, 1)
    embedding = np.arange(6, dtype=np.float32).reshape(3, 2)
    labels = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    path = tmp_path / "b.npz"

    save_study_bundle(embedding, pixels, labels, "MNIST", 2, 43, path)
    data = load_dekm_study_bundle(path, n_rows=3)

    assert data.name == "dekm_mnist"
    assert data.n_clusters == 2
    assert data.labels.tolist() == [0, 1, 1]
    np.testing.assert_allclose(data.numeric.to_numpy(), embedding)
    assert data.reference_df.shape == (3, 16)
    assert data.reference_metric == "cosine"
    with np.load(path) as bundle:
        assert int(bundle["embedding_seed"]) == 43


def test_image_bundle_rejects_misaligned_rows(tmp_path):
    with pytest.raises(ValueError, match="one row per image"):
        save_study_bundle(
            np.zeros((3, 2)),
            np.zeros((2, 4)),
            np.zeros(3),
            "USPS",
            2,
            42,
            tmp_path / "b",
        )
