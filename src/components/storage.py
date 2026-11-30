"""
Storage module for persisting scraped Google Play Store reviews to disk,
including model-generated sentiment, aspect tags, and AI recommendations
in a single consolidated JSON format.
"""
import re
import sys
import json
import datetime
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import numpy as np
import pandas as pd

# Ensure project root and source directories are in sys.path
_COMPONENTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _COMPONENTS_DIR.parent
_PROJECT_ROOT = _SRC_DIR.parent
for _p in (_COMPONENTS_DIR, _SRC_DIR, _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.components.config import DATA_DIR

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
    timestamp: Optional[datetime.datetime] = None,
    extension: str = "json"
) -> str:
    """
    Formats review filename according to: timestamp_reviewcount_reviewtype.json
    Reviewtype is 'most_relevant' or 'newest'.
    """
    ts = timestamp or datetime.datetime.now()
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    sort_clean = str(sort_order).strip().lower()
    review_type = "most_relevant" if "relevant" in sort_clean else "newest"
    ext = extension.lstrip(".")
    return f"{ts_str}_{int(review_count)}_{review_type}.{ext}"


def _sanitize_for_json(obj: Any) -> Any:
    """
    Recursively converts numpy, pandas, and datetime types into pure JSON-serializable types.
    """
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series, set)):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (datetime.datetime, datetime.date, pd.Timestamp, np.datetime64)):
        return obj.isoformat() if hasattr(obj, "isoformat") else str(obj)
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except (ValueError, TypeError):
        pass
    return obj


def save_reviews_to_json(
    app_id: str,
    reviews: Union[List[Dict[str, Any]], pd.DataFrame],
    sort_order: str = "Most Relevant",
    base_dir: Optional[Path] = None,
    timestamp: Optional[datetime.datetime] = None,
    suggestions: Optional[str] = None
) -> Optional[Path]:
    """
    Saves scraped reviews, model-generated sentiment, aspect tags, and AI suggestions
    to a single structured JSON file under base_dir/<app_id>/<filename>.json.

    Args:
        app_id: Google Play package name (e.g. 'com.whatsapp').
        reviews: DataFrame or List of review dictionaries.
        sort_order: 'Most Relevant' or 'Newest'.
        base_dir: Target base directory (defaults to config.DATA_DIR).
        timestamp: Optional explicit datetime for testing/reproducibility.
        suggestions: Optional AI recommendations markdown text from Ollama.

    Returns:
        Path to the saved JSON file, or None if reviews is empty.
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

    target_base = (Path(base_dir) if base_dir else DATA_DIR).resolve()
    safe_app = sanitize_app_id(app_id)
    app_dir = target_base / safe_app

    # Ensure app directory stays strictly inside target base directory (defense-in-depth)
    try:
        if not app_dir.resolve().is_relative_to(target_base):
            raise ValueError(f"Directory traversal detected for app_id '{app_id}'")
    except AttributeError:
        # Fallback for older python Path compatibility
        app_dir.resolve().relative_to(target_base)

    app_dir.mkdir(parents=True, exist_ok=True)

    # Ensure 'tags' string is populated from 'labels' if present
    if "labels" in df.columns and "tags" not in df.columns:
        df["tags"] = df["labels"].apply(
            lambda lbls: ", ".join(str(l).strip() for l in lbls if l and str(l).strip().lower() != "unknown")
            if isinstance(lbls, (list, tuple))
            else (str(lbls).strip() if pd.notna(lbls) else "")
        )

    # Preferred column ordering for maximum clarity
    # When 'tags' is present, exclude 'labels' to avoid duplicating aspect categorization
    preferred_order = [
        "reviewId", "userName", "content", "score", "at",
        "appVersion", "sentiment", "tags"
    ]
    if "tags" not in df.columns and "labels" in df.columns:
        preferred_order.append("labels")

    ordered_cols = [c for c in preferred_order if c in df.columns]
    remaining_cols = [
        c for c in df.columns
        if c not in ordered_cols and c not in ("content_processed", "labels")
    ]
    export_df = df[ordered_cols + remaining_cols]

    # Sanitize each record for clean JSON output
    raw_records = export_df.to_dict(orient="records")
    sanitized_reviews = [_sanitize_for_json(r) for r in raw_records]

    ts = timestamp or datetime.datetime.now()
    sort_clean = str(sort_order).strip().lower()
    review_type = "most_relevant" if "relevant" in sort_clean else "newest"

    filename = format_review_filename(
        sort_order=sort_order,
        review_count=len(sanitized_reviews),
        timestamp=ts,
        extension="json"
    )
    file_path = app_dir / filename

    suggestions_content = (
        suggestions.strip() if suggestions and isinstance(suggestions, str) else ""
    )

    payload = {
        "app_id": app_id,
        "timestamp": ts.isoformat(),
        "review_count": len(sanitized_reviews),
        "sort_order": review_type,
        "reviews": sanitized_reviews,
        "ai-suggestions": suggestions_content
    }

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(
            "Saved %d reviews with sentiment, tags, and AI suggestions to %s",
            len(sanitized_reviews),
            file_path
        )
        return file_path
    except Exception as e:
        logger.error("Failed to save reviews to JSON at %s: %s", file_path, e)
        raise


def save_reviews_to_csv(
    app_id: str,
    reviews: Union[List[Dict[str, Any]], pd.DataFrame],
    sort_order: str = "Most Relevant",
    base_dir: Optional[Path] = None,
    timestamp: Optional[datetime.datetime] = None,
    suggestions: Optional[str] = None
) -> Optional[Path]:
    """
    Deprecated backwards-compatibility wrapper: delegates to save_reviews_to_json.
    """
    logger.warning("save_reviews_to_csv is deprecated, redirecting to save_reviews_to_json")
    return save_reviews_to_json(
        app_id=app_id,
        reviews=reviews,
        sort_order=sort_order,
        base_dir=base_dir,
        timestamp=timestamp,
        suggestions=suggestions
    )
