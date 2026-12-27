"""TraceAutopsy: Deterministic reasoning-dataset hygiene and forensics CLI."""

__version__ = "1.0.0"

from .detectors import (
    analyze_rows,
    approx_tokens,
    detect_schema_kind,
    extract_card_claimed_rows,
    extract_fields_from_row,
    has_12gram_loop,
    math_answers_equivalent,
)
from .hf_client import compute_stratified_offsets, http_get_json, scan_hf_dataset
from .render import render_html_scorecard

__all__ = [
    "__version__",
    "analyze_rows",
    "approx_tokens",
    "compute_stratified_offsets",
    "detect_schema_kind",
    "extract_card_claimed_rows",
    "extract_fields_from_row",
    "has_12gram_loop",
    "http_get_json",
    "math_answers_equivalent",
    "render_html_scorecard",
    "scan_hf_dataset",
]
