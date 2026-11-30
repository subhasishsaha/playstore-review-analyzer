"""
Unit tests for SentimentClassifier architecture, resource resolution, and ModelBundle inference.
"""
import unittest
from pathlib import Path
from unittest.mock import MagicMock
import joblib
import torch

from src.components.models import (
    _resolve_resource_path,
    ModelBundle,
    load_resources
)
from src.components.config import (
    HF_MLB_FILE,
    HF_ENSEMBLE_FILE,
    HF_TFIDF_FILE,
    HF_SENTIMENT_WEIGHTS_FILE,
)


class TestModels(unittest.TestCase):
    def test_local_model_paths_exist(self):
        for resource in [HF_MLB_FILE, HF_ENSEMBLE_FILE, HF_TFIDF_FILE, HF_SENTIMENT_WEIGHTS_FILE]:
            resolved = _resolve_resource_path(resource)
            self.assertTrue(Path(resolved).is_file(), f"File {resolved} should exist locally.")

    def test_predict_methods_alignment_and_empty_handling(self):
        # Load actual local scikit-learn models from repository
        mlb = joblib.load(_resolve_resource_path(HF_MLB_FILE))
        ensemble = joblib.load(_resolve_resource_path(HF_ENSEMBLE_FILE))
        tfidf = joblib.load(_resolve_resource_path(HF_TFIDF_FILE))

        # Hermetic mocks for tokenizer & neural network to prevent external hub network calls
        mock_tokenizer = MagicMock()
        mock_tokenizer.side_effect = lambda batch, **kwargs: {
            "input_ids": torch.zeros((len(batch), 16), dtype=torch.long),
            "attention_mask": torch.ones((len(batch), 16), dtype=torch.long),
        }

        mock_sentiment_model = MagicMock()
        # Returns [neg_logit, pos_logit] where pos > neg (class 1 -> Positive)
        mock_sentiment_model.side_effect = lambda ids, mask: torch.tensor(
            [[0.2, 0.8]] * ids.shape[0]
        )

        bundle = ModelBundle(mlb, ensemble, tfidf, mock_tokenizer, mock_sentiment_model)

        # 1. Empty list
        self.assertEqual(bundle.predict_labels([]), [])
        self.assertEqual(bundle.predict_sentiments([]), [])

        # 2. Mixed inputs: empty string, whitespace, non-string, valid text
        mixed = ["Awesome app, loved the dark mode interface!", "", "   ", "Terrible crash on login."]
        labels = bundle.predict_labels(mixed)
        sentiments = bundle.predict_sentiments(mixed)

        # Output lengths must strictly equal input length
        self.assertEqual(len(labels), len(mixed))
        self.assertEqual(len(sentiments), len(mixed))

        # Check default fallback for empty positions
        self.assertEqual(labels[1], ("unknown",))
        self.assertEqual(labels[2], ("unknown",))
        self.assertIsInstance(labels[0], tuple)
        self.assertIsInstance(labels[3], tuple)

        self.assertIn(sentiments[0], ("Positive", "Negative"))
        self.assertIn(sentiments[3], ("Positive", "Negative"))

    def test_load_resources_singleton(self):
        import src.components.models as models_mod
        sentinel_bundle = MagicMock()
        old_bundle = models_mod._GLOBAL_MODEL_BUNDLE
        try:
            models_mod._GLOBAL_MODEL_BUNDLE = sentinel_bundle
            result = load_resources()
            self.assertEqual(result, sentinel_bundle)
        finally:
            models_mod._GLOBAL_MODEL_BUNDLE = old_bundle


if __name__ == "__main__":
    unittest.main()
