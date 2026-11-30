"""
Unit tests for review persistence and storage utilities in JSON format.
"""
import unittest
import tempfile
import shutil
import json
import datetime
from pathlib import Path
import pandas as pd

from src.components.storage import (
    sanitize_app_id,
    format_review_filename,
    save_reviews_to_json,
    save_reviews_to_csv,
    get_review_sort_type,
)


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

    def test_get_review_sort_type(self):
        self.assertEqual(get_review_sort_type("Most Relevant"), "most_relevant")
        self.assertEqual(get_review_sort_type("relevant"), "most_relevant")
        self.assertEqual(get_review_sort_type("Newest"), "newest")
        self.assertEqual(get_review_sort_type("other"), "newest")

    def test_format_review_filename(self):
        fixed_time = datetime.datetime(2026, 11, 29, 22, 45, 0)
        # Most Relevant (defaults to json)
        fn1 = format_review_filename("Most Relevant", 100, timestamp=fixed_time)
        self.assertEqual(fn1, "20261129_224500_100_most_relevant.json")

        # Newest
        fn2 = format_review_filename("Newest", 50, timestamp=fixed_time)
        self.assertEqual(fn2, "20261129_224500_50_newest.json")

    def test_save_reviews_to_json_empty(self):
        result = save_reviews_to_json("com.example.app", [], base_dir=self.test_dir)
        self.assertIsNone(result)

        df_empty = pd.DataFrame()
        result_df = save_reviews_to_json("com.example.app", df_empty, base_dir=self.test_dir)
        self.assertIsNone(result_df)

    def test_save_reviews_to_json_structure(self):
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

        saved_path = save_reviews_to_json(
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
        self.assertEqual(saved_path.name, "20261129_153000_2_most_relevant.json")

        # Verify no auxiliary markdown or csv files exist (single clean JSON file)
        all_files = list(saved_path.parent.iterdir())
        self.assertEqual(len(all_files), 1)
        self.assertEqual(all_files[0], saved_path)

        # Parse JSON and verify structured contents
        with open(saved_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["app_id"], "com.whatsapp")
        self.assertEqual(data["review_count"], 2)
        self.assertEqual(data["sort_order"], "most_relevant")
        self.assertIn("reviews", data)
        self.assertIn("ai-suggestions", data)
        self.assertEqual(data["ai-suggestions"], suggestions_text.strip())
        # Verify no duplicate/redundant snake_case key exists
        self.assertNotIn("ai_suggestions", data)

        # Check reviews array contents
        reviews_list = data["reviews"]
        self.assertEqual(len(reviews_list), 2)
        self.assertEqual(reviews_list[0]["userName"], "Alice")
        self.assertEqual(reviews_list[0]["sentiment"], "Positive")
        self.assertEqual(reviews_list[0]["tags"], "Features")
        # Verify no duplicate 'labels' key when 'tags' is already populated
        self.assertNotIn("labels", reviews_list[0])

        self.assertEqual(reviews_list[1]["userName"], "Bob")
        self.assertEqual(reviews_list[1]["sentiment"], "Negative")
        self.assertEqual(reviews_list[1]["tags"], "Bugs, Login Problems")
        self.assertNotIn("labels", reviews_list[1])

    def test_save_reviews_to_json_dataframe_input(self):
        df_input = pd.DataFrame([
            {
                "userName": "Charlie",
                "content": "Terrible battery drain.",
                "score": 2,
                "sentiment": "Negative",
                "labels": ["Performance"]
            }
        ])
        saved_path = save_reviews_to_json(
            app_id="com.spotify.music",
            reviews=df_input,
            sort_order="Newest",
            base_dir=self.test_dir,
            suggestions="Optimize background audio thread."
        )
        self.assertIsNotNone(saved_path)
        self.assertEqual(saved_path.suffix, ".json")

        with open(saved_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.assertEqual(len(payload["reviews"]), 1)
        self.assertEqual(payload["reviews"][0]["sentiment"], "Negative")
        self.assertEqual(payload["reviews"][0]["tags"], "Performance")
        self.assertNotIn("labels", payload["reviews"][0])
        self.assertEqual(payload["ai-suggestions"], "Optimize background audio thread.")
        self.assertNotIn("ai_suggestions", payload)

    def test_backward_compatibility_save_reviews_to_csv(self):
        df_input = pd.DataFrame([{"userName": "Dave", "content": "Smooth UI."}])
        saved_path = save_reviews_to_csv(
            app_id="com.test.app",
            reviews=df_input,
            base_dir=self.test_dir
        )
        self.assertIsNotNone(saved_path)
        self.assertTrue(saved_path.name.endswith(".json"))


if __name__ == "__main__":
    unittest.main()
