"""
Storage module for persisting scraped Google Play Store reviews to disk,
including model-generated sentiment, aspect tags, and AI recommendations.
"""
import re
import datetime
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import pandas as pd

from src.config import DATA_DIR

logger = logging.getLogger(__name__)


def sanitize_app_id(app_id: str) -> str:
    """
    Sanitizes an app ID for safe filesystem folder naming to prevent directory traversal.
    E.g. 'com.whatsapp' -> 'com.whatsapp', '../../etc' -> 'etc'.
    """
    clean = str(app_id).strip()
    clean = clean.replace("/", "_").replace("\\", "_")
    clean = re.sub(r"\.\.+", "_", clean)
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", clean)
    safe = safe.strip("._-")
    return safe or "unknown_app"


def format_review_filename(
    sort_order: str,
    review_count: int,
    timestamp: Optional[datetime.datetime] = None
) -> str:
    """
    Formats review filename according to: timestamp_reviewcount_reviewtype.csv
    Reviewtype is 'most_relevant' or 'newest'.
    """
    ts = timestamp or datetime.datetime.now()
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    sort_clean = str(sort_order).strip().lower()
    review_type = "most_relevant" if "relevant" in sort_clean else "newest"
    return f"{ts_str}_{int(review_count)}_{review_type}.csv"


def save_reviews_to_csv(
    app_id: str,
    reviews: Union[List[Dict[str, Any]], pd.DataFrame],
    sort_order: str = "Most Relevant",
    base_dir: Optional[Path] = None,
    timestamp: Optional[datetime.datetime] = None,
    suggestions: Optional[str] = None
) -> Optional[Path]:
    """
    Saves scraped reviews, including model-generated sentiment and tags, to a CSV file
    under base_dir/<app_id>/<filename>. Optionally saves accompanying AI suggestions.

    Args:
        app_id: Google Play package name (e.g. 'com.whatsapp').
        reviews: DataFrame or List of review dictionaries with content, sentiment, and tags/labels.
        sort_order: 'Most Relevant' or 'Newest'.
        base_dir: Target base directory (defaults to config.DATA_DIR).
        timestamp: Optional explicit datetime for testing/reproducibility.
        suggestions: Optional AI recommendations markdown text from Ollama.

    Returns:
        Path to the saved CSV file, or None if reviews is empty.
    """
    if reviews is None:
        return None

    if isinstance(reviews, (list, tuple)):
        if len(reviews) == 0:
            return None
        df = pd.DataFrame(reviews)
    elif isinstance(reviews, pd.DataFrame):
        if reviews.empty:
            return None
        df = reviews.copy()
    else:
        return None

    if df.empty:
        return None

    target_base = Path(base_dir) if base_dir else DATA_DIR
    safe_app = sanitize_app_id(app_id)
    app_dir = target_base / safe_app
    app_dir.mkdir(parents=True, exist_ok=True)

    # Ensure 'tags' column is populated from 'labels' if present
    if "labels" in df.columns and "tags" not in df.columns:
        df["tags"] = df["labels"].apply(
            lambda lbls: ", ".join(str(l).strip() for l in lbls if l and str(l).strip().lower() != "unknown")
            if isinstance(lbls, (list, tuple))
            else (str(lbls).strip() if pd.notna(lbls) else "")
        )

    # Preferred column ordering for maximum clarity
    preferred_order = [
        "reviewId", "userName", "content", "score", "at",
        "appVersion", "sentiment", "tags", "labels"
    ]
    ordered_cols = [c for c in preferred_order if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in ordered_cols and c != "content_processed"]
    export_df = df[ordered_cols + remaining_cols]

    filename = format_review_filename(
        sort_order=sort_order,
        review_count=len(export_df),
        timestamp=timestamp
    )
    file_path = app_dir / filename

    try:
        export_df.to_csv(file_path, index=False, encoding="utf-8")
        logger.info("Saved %d reviews with sentiment and tags to %s", len(export_df), file_path)

        # Save accompanying AI recommendations markdown if provided
        if suggestions and isinstance(suggestions, str) and suggestions.strip():
            md_filename = filename.rsplit(".", 1)[0] + "_suggestions.md"
            md_path = app_dir / md_filename
            md_path.write_text(suggestions.strip(), encoding="utf-8")
            logger.info("Saved accompanying AI suggestions to %s", md_path)

        return file_path
    except Exception as e:
        logger.error("Failed to save reviews to CSV at %s: %s", file_path, e)
        raise
