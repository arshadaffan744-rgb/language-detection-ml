import re
import unicodedata
from pathlib import Path
from typing import Tuple, List

import pandas as pd

try:
    from langcodes import Language  # optional
except Exception:  # pragma: no cover
    Language = None  # type: ignore


def normalize_text(text: str) -> str:
    """Basic normalization: ensure NFC, trim spaces, collapse inner whitespace.
    Keep diacritics because they are important for language ID.
    """
    s = str(text)
    s = unicodedata.normalize("NFC", s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def clean_text(text: str, lowercase: bool = True) -> str:
    s = normalize_text(text)
    if lowercase:
        s = s.lower()
    return s


def _read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Try multiple encodings commonly seen on Windows downloads."""
    encodings = [None, "utf-8", "utf-8-sig", "cp1252", "latin1"]
    errors = []
    for enc in encodings:
        try:
            if enc is None:
                return pd.read_csv(csv_path)
            return pd.read_csv(csv_path, encoding=enc)
        except Exception as e:  # try next
            errors.append((enc, str(e)))
            continue
    # If all fail, raise the last error
    raise RuntimeError(f"Failed to read CSV at {csv_path}. Tried encodings: {encodings}. Last error: {errors[-1] if errors else 'unknown'}")


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = _read_csv_robust(csv_path)
    # Standardize column names
    text_col = next((c for c in df.columns if str(c).lower().strip() == "text"), None)
    lang_col = next((c for c in df.columns if str(c).lower().strip() in {"language", "lang", "label"}), None)
    if text_col is None or lang_col is None:
        raise ValueError("CSV must contain 'text' and 'language' (or 'lang'/'label') columns")
    df = df[[text_col, lang_col]].rename(columns={text_col: "text", lang_col: "language"})
    df = df.dropna(subset=["text", "language"])  # drop empty
    df["text"] = df["text"].astype(str).map(clean_text)
    df["language"] = df["language"].astype(str).map(lambda s: s.strip())
    # Drop duplicates
    df = df.drop_duplicates(subset=["text", "language"]).reset_index(drop_by=True) if hasattr(pd.DataFrame, 'drop_by') else df.drop_duplicates(subset=["text", "language"]).reset_index(drop=True)
    return df


def language_name(lang_code: str) -> str:
    code = (lang_code or "").strip()
    if not code:
        return "Unknown"
    if Language is None:
        return code
    try:
        return Language.get(code).display_name("en")
    except Exception:
        return code


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
