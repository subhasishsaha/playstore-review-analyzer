"""
Storage module for persisting scraped Google Play Store reviews to disk.
"""
import re
import datetime
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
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
    reviews: List[Dict[str, Any]],
    sort_order: str = "Most Relevant",
    base_dir: Optional[Path] = None,
    timestamp: Optional[datetime.datetime] = None
) -> Optional[Path]:
    """
    Saves scraped reviews to a CSV file under base_dir/<app_id>/<filename>.

    Args:
        app_id: Google Play package name (e.g. 'com.whatsapp').
        reviews: List of review dictionaries returned by scraper.
        sort_order: 'Most Relevant' or 'Newest'.
        base_dir: Target base directory (defaults to config.DATA_DIR).
        timestamp: Optional explicit datetime for testing/reproducibility.

    Returns:
        Path to the saved CSV file, or None if reviews is empty.
    """
    if not reviews:
        return None

    target_base = Path(base_dir) if base_dir else DATA_DIR
    safe_app = sanitize_app_id(app_id)
    app_dir = target_base / safe_app
    app_dir.mkdir(parents=True, exist_ok=True)

    filename = format_review_filename(
        sort_order=sort_order,
        review_count=len(reviews),
        timestamp=timestamp
    )
    file_path = app_dir / filename

    try:
        df = pd.DataFrame(reviews)
        df.to_csv(file_path, index=False, encoding="utf-8")
        logger.info("Saved %d reviews to %s", len(reviews), file_path)
        return file_path
    except Exception as e:
        logger.error("Failed to save reviews to CSV at %s: %s", file_path, e)
        raise
