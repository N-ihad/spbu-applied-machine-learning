import unittest
from itertools import combinations

import numpy as np

from data import synthetic_datasets
from experiment import evaluate
from quantizers import (
    ALL_CODES,
    BOOKS,
    EDGES,
    TREES,
    WORDS,
    Quantizer,
    fit_tree_books,
    pack,
    refine,
    train_product,
)


def exhaustive_squared_error(model: Quantizer, x: np.ndarray) -> np.ndarray:
    vectors = model.decode(np.arange(256))
    return ((x[:, None, :] - vectors) ** 2).sum(axis=2).min(axis=1)


class QuantizationTests(unittest.TestCase):
    def test_every_code_fits_in_one_byte(self) -> None:
        codes = pack(ALL_CODES)
        self.assertEqual(codes.dtype, np.uint8)
        np.testing.assert_array_equal(codes, np.arange(256))
        np.testing.assert_array_equal(ALL_CODES[codes], ALL_CODES)

    def test_product_and_additive_choose_nearest_reconstruction(self) -> None:
        rng = np.random.default_rng(42)
        train = rng.normal(size=(80, 9))
        test = rng.normal(size=(13, 9))
        pq = train_product(train, 11)
        self.assertTrue(np.all(np.any(pq.books != 0, axis=1).sum(axis=0) == 1))
        aq = Quantizer("additive", rng.normal(size=(BOOKS, WORDS, 9)))
        for model in (pq, aq):
            codes = model.encode(test)
            self.assertEqual(codes.nbytes, len(test))
            actual = ((test - model.decode(codes)) ** 2).sum(axis=1)
            np.testing.assert_allclose(
                actual, exhaustive_squared_error(model, test)
            )

    def test_dynamic_programming_matches_enumeration_on_all_tree_shapes(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        self.assertEqual(len(TREES), 16)
        test = rng.normal(size=(17, 7))
        for tree in TREES:
            books = np.zeros((BOOKS, WORDS, test.shape[1]))
            for dim in range(test.shape[1]):
                for vertex in EDGES[tree[dim % 3]]:
                    books[vertex, :, dim] = rng.normal(size=WORDS)
            model = Quantizer("tree", books, tuple(EDGES[e] for e in tree))
            reconstructed = model.decode(model.encode(test))
            cost = ((test - reconstructed) ** 2).sum(axis=1)
            np.testing.assert_allclose(
                cost, exhaustive_squared_error(model, test)
            )

    def test_tree_fit_minimizes_fixed_code_error(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.normal(size=(60, 9))
        codes = rng.integers(0, 256, size=len(x), dtype=np.uint8)
        design = np.eye(WORDS)[ALL_CODES[codes]].reshape(len(x), -1)
        model = fit_tree_books(design.T @ design, design.T @ x)
        residuals = []
        for left, right in EDGES:
            blocks = design.reshape(len(x), BOOKS, WORDS)[:, [left, right], :]
            pair = blocks.reshape(len(x), -1)
            coef = np.linalg.lstsq(pair, x, rcond=None)[0]
            residuals.append(((x - pair @ coef) ** 2).sum(axis=0))
        expected = min(
            np.min(np.array(residuals)[list(t)], axis=0).sum() for t in TREES
        )
        actual = np.sum((x - model.decode(codes)) ** 2)
        self.assertAlmostEqual(actual, expected)
        for a, b in combinations(range(BOOKS), 2):
            if (a, b) not in model.edges:
                np.testing.assert_allclose(
                    model.books[a] @ model.books[b].T, 0
                )

    def test_refinement_decreases_training_error(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(120, 11))
        model = train_product(x, 11)
        for method in ("additive", "tree"):
            updated, history = refine(x, model, method, max_steps=8)
            self.assertTrue(np.all(np.diff(history) <= 1e-10))
            measured = np.mean((x - updated.decode(updated.encode(x))) ** 2)
            self.assertAlmostEqual(measured, history[-1])

    def test_error_uses_test_coordinates_and_shared_baseline(self) -> None:
        model = Quantizer("product", np.zeros((BOOKS, WORDS, 4)))
        test = np.array([[1.0, -1.0, 1.0, -1.0], [3.0, 3.0, 3.0, 3.0]])
        metrics = evaluate(model, test, baseline_mse=10)
        self.assertEqual(metrics["test_mse"], 5.0)
        self.assertEqual(metrics["test_nmse"], 0.5)

    def test_synthetic_splits_share_centers_and_use_independent_noise(
        self,
    ) -> None:
        random, clusters = synthetic_datasets(120, 40, 16, 4, 42)
        _, repeat = synthetic_datasets(120, 40, 16, 4, 42)
        np.testing.assert_array_equal(clusters.test, repeat.test)
        np.testing.assert_array_equal(
            np.bincount(clusters.train_labels), [30] * 4
        )
        np.testing.assert_array_equal(
            np.bincount(clusters.test_labels), [10] * 4
        )
        fit = np.stack(
            [
                clusters.train[clusters.train_labels == i].mean(axis=0)
                for i in range(4)
            ]
        )
        nearest = (
            ((clusters.test[:, None] - fit) ** 2).sum(axis=2).argmin(axis=1)
        )
        np.testing.assert_array_equal(nearest, clusters.test_labels)
        self.assertFalse(np.array_equal(random.train[:40], random.test))
        self.assertFalse(np.array_equal(clusters.train[:40], clusters.test))


if __name__ == "__main__":
    unittest.main()
