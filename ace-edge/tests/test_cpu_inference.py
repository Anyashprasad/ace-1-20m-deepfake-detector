"""CPU inference tests. Random weights only: no GPU, download or network needed."""
import importlib.util
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from ace_edge import CLASS_NAMES, inference
from ace_edge.data import build_dataset

HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None


class FailClosedTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_missing_weights_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            inference.load_release_model(None, self.root / "absent.weights.h5")

    def test_tampered_weights_are_rejected_before_loading(self):
        weights = self.root / "tampered.weights.h5"
        weights.write_bytes(b"not the release")
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            inference.load_release_model(None, weights)

    def run_cli(self, *arguments):
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["ace_edge.inference", *map(str, arguments)]), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                inference.main()
        self.assertEqual(raised.exception.code, 2)
        return stderr.getvalue()

    def test_cli_names_the_download_when_weights_are_missing(self):
        message = self.run_cli("--weights", self.root / "absent.h5", "--image", "x.jpg")
        self.assertIn(inference.RELEASE_WEIGHTS_URL, message)

    def test_cli_reports_missing_image(self):
        weights = self.root / "any.h5"
        weights.touch()
        self.assertIn("image not found", self.run_cli("--weights", weights, "--image", self.root / "absent.jpg"))


@unittest.skipUnless(HAS_TENSORFLOW, "TensorFlow is not installed")
class CpuInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf

        cls.tf = tf
        tf.keras.utils.set_random_seed(2401)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        pixels = np.random.default_rng(2401).integers(0, 256, (2, 96, 128, 3), dtype=np.uint8)
        cls.image, cls.other = root / "image.png", root / "other.png"
        Image.fromarray(pixels[0]).save(cls.image)
        Image.fromarray(pixels[1]).save(cls.other)

        cls.original = inference.build_ace_edge(tf, backbone_weights=None)
        cls.weights = root / "random.weights.h5"
        cls.original.save_weights(cls.weights)
        cls.model = inference.load_release_model(tf, cls.weights, verify_checksum=False)

    def predict(self, model=None, local=None):
        result = inference.predict_image(self.tf, model or self.model, self.image, local)
        return np.array([result["probabilities"][name] for name in CLASS_NAMES]), result

    def test_architecture_matches_release_parameter_count(self):
        self.assertEqual(self.model.count_params(), 3_002_115)

    def test_decode_normalizes_to_model_input(self):
        image = inference.decode_image(self.tf, self.image).numpy()
        self.assertEqual(image.shape, (224, 224, 3))
        self.assertGreaterEqual(image.min(), -1.0)
        self.assertLessEqual(image.max(), 1.0)
        self.assertLess(image.min(), 0.0)

    def test_prediction_is_a_distribution_over_canonical_classes(self):
        probabilities, result = self.predict()
        self.assertAlmostEqual(probabilities.sum(), 1.0, places=5)
        self.assertEqual(result["predicted_class"], CLASS_NAMES[probabilities.argmax()])

    def test_saved_weights_reproduce_predictions(self):
        np.testing.assert_allclose(self.predict()[0], self.predict(self.original)[0], atol=1e-6)

    def test_local_crop_only_counts_when_marked_valid(self):
        images = [inference.decode_image(self.tf, path)[None] for path in (self.image, self.other)]

        def logits(local, valid):
            probe = self.tf.keras.Model(self.model.inputs, self.model.get_layer("class_logits").output)
            return probe({"global_image": images[0], "local_image": local,
                          "local_valid": self.tf.constant([[valid]])}, training=False).numpy()

        np.testing.assert_array_equal(logits(images[0], 0.0), logits(images[1], 0.0))
        self.assertFalse(np.array_equal(logits(images[0], 0.0), logits(images[0], 1.0)))

    def test_dataset_emits_per_sample_reliability_targets(self):
        frame = pd.DataFrame({
            "sample_id": ["a", "b"], "path": [str(self.image), str(self.other)],
            "local_path": [str(self.image), str(self.other)], "local_valid": [0, 1], "class_id": [0, 2],
            "locality_target": [0.0, 1.0], "reliability_target": [0.25, 0.75],
        })
        dataset = build_dataset(self.tf, frame, 32, 2, training=False, seed=1, baseline_only=False)
        inputs, targets = next(iter(dataset))
        self.assertEqual(inputs["global_image"].shape, (2, 32, 32, 3))
        np.testing.assert_allclose(targets["reliability"].numpy().ravel(), [0.25, 0.75])
        np.testing.assert_array_equal(targets["class_probs"].numpy().argmax(1), [0, 2])


if __name__ == "__main__":
    unittest.main()
