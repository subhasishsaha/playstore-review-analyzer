"""
Play Store Review Analyzer package.
"""

__all__ = [
    "SentimentClassifier",
    "load_resources",
    "preprocess",
    "filter_english_sentences",
    "prepare_cleaned_reviews",
    "clean_aspect_label",
    "format_aspect_tags",
    "scrape_reviews",
    "prepare_label_to_reviews",
    "generate_suggestions",
    "analyze_reviews_data",
    "app",
    "run_server",
]


def __getattr__(name: str):
    if name in ("SentimentClassifier", "load_resources"):
        from src.components import models
        return getattr(models, name)
    if name in ("preprocess", "filter_english_sentences", "prepare_cleaned_reviews"):
        from src.components import preprocessing
        return getattr(preprocessing, name)
    if name == "scrape_reviews":
        from src.components import scraper
        return getattr(scraper, name)
    if name in ("prepare_label_to_reviews", "generate_suggestions"):
        from src.components import suggestions
        return getattr(suggestions, name)
    if name == "analyze_reviews_data":
        from src.components import pipeline
        return getattr(pipeline, name)
    if name in ("app", "run_server"):
        from src.components import api
        return getattr(api, name)
    raise AttributeError(f"module 'src' has no attribute '{name}'")
