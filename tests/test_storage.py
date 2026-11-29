"""
Unit tests for review persistence and storage utilities.
"""
import unittest
import tempfile
import shutil
import datetime
from pathlib import Path
import pandas as pd

from src.storage import sanitize_app_id, format_review_filename, save_reviews_to_csv


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="playstore_test_data_"))

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_sanitize_app_id(self):
        self.assertEqual(sanitize_app_id("com.whatsapp"), "com.whatsapp")
        self.assertEqual(sanitize_app_id("com.google.android.gm"), "com.google.android.gm")
        # Path traversal characters replaced and stripped
        sanitized = sanitize_app_id("../../etc/passwd")
        self.assertNotIn("..", sanitized)
        self.assertNotIn("/", sanitized)
        self.assertNotIn("\\", sanitized)
        # Empty string fallback
        self.assertEqual(sanitize_app_id(""), "unknown_app")

    def test_format_review_filename(self):
        fixed_time = datetime.datetime(2026, 11, 29, 22, 45, 0)
        # Most Relevant
        fn1 = format_review_filename("Most Relevant", 100, timestamp=fixed_time)
        self.assertEqual(fn1, "20261129_224500_100_most_relevant.csv")

        # Newest
        fn2 = format_review_filename("Newest", 50, timestamp=fixed_time)
        self.assertEqual(fn2, "20261129_224500_50_newest.csv")

    def test_save_reviews_to_csv_empty(self):
        result = save_reviews_to_csv("com.example.app", [], base_dir=self.test_dir)
        self.assertIsNone(result)

    def test_save_reviews_to_csv_with_sentiment_and_tags(self):
        sample_reviews = [
            {
                "reviewId": "rev-1",
                "userName": "Alice",
                "content": "Great app, highly recommend!",
                "score": 5,
                "at": "2026-11-20T10:00:00",
                "appVersion": "1.0.0",
                "sentiment": "Positive",
                "labels": ["Features"]
            },
            {
                "reviewId": "rev-2",
                "userName": "Bob",
                "content": "Crashes on login after recent update.",
                "score": 1,
                "at": "2026-11-21T11:00:00",
                "appVersion": "1.0.1",
                "sentiment": "Negative",
                "labels": ["Bugs", "Login Problems"]
            }
        ]

        fixed_time = datetime.datetime(2026, 11, 29, 15, 30, 0)
        suggestions_text = "### Suggestions for: Bugs\n1. Fix authentication crash.\n"

        saved_path = save_reviews_to_csv(
            app_id="com.whatsapp",
            reviews=sample_reviews,
            sort_order="Most Relevant",
            base_dir=self.test_dir,
            timestamp=fixed_time,
            suggestions=suggestions_text
        )

        self.assertIsNotNone(saved_path)
        self.assertTrue(saved_path.is_file())
        self.assertEqual(saved_path.parent.name, "com.whatsapp")
        self.assertEqual(saved_path.name, "20261129_153000_2_most_relevant.csv")

        # Verify CSV contents including model-generated sentiment and tags
        loaded_df = pd.read_csv(saved_path)
        self.assertEqual(len(loaded_df), 2)
        self.assertIn("reviewId", loaded_df.columns)
        self.assertIn("sentiment", loaded_df.columns)
        self.assertIn("tags", loaded_df.columns)
        self.assertEqual(loaded_df.iloc[0]["sentiment"], "Positive")
        self.assertEqual(loaded_df.iloc[0]["tags"], "Features")
        self.assertEqual(loaded_df.iloc[1]["sentiment"], "Negative")
        self.assertEqual(loaded_df.iloc[1]["tags"], "Bugs, Login Problems")

        # Verify companion suggestions markdown file was created
        md_file = saved_path.parent / "20261129_153000_2_most_relevant_suggestions.md"
        self.assertTrue(md_file.is_file())
        self.assertIn("Fix authentication crash", md_file.read_text(encoding="utf-8"))

    def test_save_reviews_to_csv_dataframe_input(self):
        df_input = pd.DataFrame([
            {
                "userName": "Charlie",
                "content": "Terrible battery drain.",
                "score": 2,
                "sentiment": "Negative",
                "tags": "Performance"
            }
        ])
        saved_path = save_reviews_to_csv(
            app_id="com.spotify.music",
            reviews=df_input,
            sort_order="Newest",
            base_dir=self.test_dir
        )
        self.assertIsNotNone(saved_path)
        loaded = pd.read_csv(saved_path)
        self.assertEqual(loaded.iloc[0]["sentiment"], "Negative")
        self.assertEqual(loaded.iloc[0]["tags"], "Performance")


if __name__ == "__main__":
    unittest.main()
