"""HuggingFace Hub and datasets-server HTTP client with stratified sampling.

Python 3.8+ standard library only. Retries transient HTTP 429/502/503/504 errors
with short bounded backoff and never writes verbatim dataset text to disk.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .detectors import (
    CANARY_RE,
    _unique_bench_mentions,
    analyze_rows,
    extract_card_claimed_rows,
)

HF_API = "https://huggingface.co/api"
DS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "TraceAutopsy/1.0.0"
RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})
_RETRY_BACKOFF_SECS = (2.0, 5.0)
_POLITE_CHUNK_DELAY_SECS = 0.6
_LOCAL_PATH_RE = re.compile(r"/(?:home|Users)/[^\s'\":]+")


def _sanitize_error(err: Any, max_len: int = 180) -> str:
    txt = str(err).replace("\n", " ").replace("\r", " ").strip()
    txt = _LOCAL_PATH_RE.sub("<path>", txt)
    return txt[:max_len]


def _retry_after_seconds(headers: Any, default_wait: float) -> float:
    if headers is None:
        return default_wait
    raw = headers.get("Retry-After")
    if raw is None:
        return default_wait
    try:
        secs = float(str(raw).strip())
        if secs > 0:
            return min(secs, 15.0)
    except ValueError:
        pass
    return default_wait


def http_get_json(
    url: str,
    timeout: int = 25,
    max_retries: int = 2,
) -> Tuple[int, Any]:
    """GET JSON with bounded retries on HTTP 429/502/503/504."""
    attempts = max(0, max_retries) + 1
    last_code = 0
    last_payload = {"error": "uninitialized"}  # type: Any
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return resp.getcode(), json.loads(body)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"error": _sanitize_error(raw)}
            last_code, last_payload = e.code, payload
            if e.code in RETRYABLE_HTTP_CODES and attempt < attempts - 1:
                base_wait = _RETRY_BACKOFF_SECS[min(attempt, len(_RETRY_BACKOFF_SECS) - 1)]
                wait = _retry_after_seconds(e.headers, base_wait)
                time.sleep(wait)
                continue
            return last_code, last_payload
        except Exception as e:
            last_code, last_payload = 0, {"error": _sanitize_error(e)}
            if attempt < attempts - 1:
                base_wait = _RETRY_BACKOFF_SECS[min(attempt, len(_RETRY_BACKOFF_SECS) - 1)]
                time.sleep(base_wait)
                continue
            return last_code, last_payload
    return last_code, last_payload


def _http_get_text(url: str, timeout: int = 15, max_bytes: int = 20000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(max_bytes).decode("utf-8", errors="replace")
    except Exception:
        return ""


def compute_stratified_offsets(
    num_rows_total: Optional[int],
    limit: int = 60,
) -> List[Tuple[int, int]]:
    """Compute up to 3 (offset, length) slices covering head, midpoint, and tail."""
    limit = max(1, int(limit))
    if num_rows_total is None or num_rows_total <= limit or limit < 3:
        length = min(limit, num_rows_total) if (num_rows_total is not None and num_rows_total > 0) else limit
        return [(0, max(1, length))]

    c0 = limit // 3
    c1 = limit // 3
    c2 = limit - c0 - c1

    off0 = 0
    off1 = max(c0, (num_rows_total - c1) // 2)
    off2 = max(off1 + c1, num_rows_total - c2)

    slices = [(off0, c0)]  # type: List[Tuple[int, int]]
    if off1 < num_rows_total:
        len1 = min(c1, num_rows_total - off1)
        if len1 > 0:
            slices.append((off1, len1))
    if off2 < num_rows_total:
        len2 = min(c2, num_rows_total - off2)
        if len2 > 0:
            slices.append((off2, len2))
    return slices


def _choose_split(
    splits: List[Dict[str, Any]],
    override: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    if override is not None:
        cfg_want, sp_want = override
        for item in splits:
            if item.get("config") == cfg_want and item.get("split") == sp_want:
                return item
        return {"config": cfg_want, "split": sp_want}
    return splits[0]


def _extract_license(meta: Any) -> str:
    if not isinstance(meta, dict):
        return "unknown"
    tags = meta.get("tags", [])
    if isinstance(tags, list):
        for t in tags:
            if isinstance(t, str) and t.startswith("license:"):
                return t.split("license:", 1)[1]
    return "unknown"


def _extract_last_modified(meta: Any) -> Optional[str]:
    if not isinstance(meta, dict):
        return None
    val = meta.get("lastModified")
    if isinstance(val, str) and val.strip():
        return val.strip()[:10]
    return None


def scan_hf_dataset(
    dataset_id: str,
    limit: int = 60,
    stratified: bool = True,
    split_override: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Scan a public HuggingFace dataset via metadata and datasets-server APIs."""
    limit = max(1, int(limit))
    q_ds = urllib.parse.quote(dataset_id, safe="")
    _, meta = http_get_json("%s/datasets/%s" % (HF_API, dataset_id))
    likes = meta.get("likes") if isinstance(meta, dict) else None
    downloads = meta.get("downloads") if isinstance(meta, dict) else None
    lic = _extract_license(meta)
    last_modified = _extract_last_modified(meta)

    card_text = _http_get_text("https://huggingface.co/datasets/%s/raw/main/README.md" % dataset_id)

    sp_code, sp = http_get_json("%s/splits?dataset=%s" % (DS_SERVER, q_ds))
    if sp_code != 200 or not isinstance(sp, dict) or not sp.get("splits"):
        err_flags = ["SCHEMA_OR_SERVER_HTTP_%d" % sp_code]
        if CANARY_RE.search(card_text or ""):
            err_flags.append("EVAL_CANARY_PRESENT")
        bench_mentions = _unique_bench_mentions(card_text or "")
        if bench_mentions:
            err_flags.append("BENCHMARK_MENTION(%s)" % ",".join(bench_mentions[:4]))
        return {
            "dataset": dataset_id,
            "likes": likes,
            "downloads": downloads,
            "license": lic,
            "last_modified": last_modified,
            "verdict": "SCHEMA_OR_SERVER_ERROR",
            "schema_kind": "unknown",
            "sampled": 0,
            "card_claimed_rows": extract_card_claimed_rows(card_text),
            "splits_http": sp_code,
            "error": _sanitize_error(sp),
            "flags": err_flags,
            "flag_row_indices": {},
            "notes": [],
        }

    chosen = _choose_split(sp["splits"], override=split_override)
    cfg_raw = str(chosen["config"])
    split_raw = str(chosen["split"])
    cfg_q = urllib.parse.quote(cfg_raw, safe="")
    split_q = urllib.parse.quote(split_raw, safe="")
    base_rows_url = "%s/rows?dataset=%s&config=%s&split=%s" % (DS_SERVER, q_ds, cfg_q, split_q)

    collected = []  # type: List[Dict[str, Any]]
    seen_indices = set()  # type: set
    sampled_offsets = []  # type: List[int]
    num_rows_total = None  # type: Optional[int]
    sampling_strategy = "head_only"

    first_len = (limit // 3) if (stratified and limit >= 3) else limit
    rc0, obj0 = http_get_json("%s&offset=0&length=%d" % (base_rows_url, first_len))
    if rc0 != 200 or not isinstance(obj0, dict):
        return {
            "dataset": dataset_id,
            "likes": likes,
            "downloads": downloads,
            "license": lic,
            "last_modified": last_modified,
            "split_scanned": "%s/%s" % (cfg_raw, split_raw),
            "verdict": "SCHEMA_OR_SERVER_ERROR",
            "schema_kind": "unknown",
            "sampled": 0,
            "rows_http": rc0,
            "error": _sanitize_error(obj0),
            "flags": ["ROWS_HTTP_%d" % rc0],
            "flag_row_indices": {},
            "notes": [],
        }

    raw_total = obj0.get("num_rows_total")
    if isinstance(raw_total, int) and raw_total >= 0:
        num_rows_total = raw_total

    sampled_offsets.append(0)
    for i, item in enumerate(obj0.get("rows", [])):
        if isinstance(item, dict):
            idx = item.get("row_idx") if isinstance(item.get("row_idx"), int) else i
            if idx not in seen_indices:
                seen_indices.add(idx)
                collected.append(item)

    if stratified and limit >= 3:
        if num_rows_total is None or num_rows_total <= limit:
            if num_rows_total is not None and num_rows_total > len(collected):
                extra_rc, extra_obj = http_get_json(
                    "%s&offset=%d&length=%d"
                    % (base_rows_url, len(collected), num_rows_total - len(collected))
                )
                if extra_rc == 200 and isinstance(extra_obj, dict):
                    sampled_offsets.append(len(collected))
                    for j, item in enumerate(extra_obj.get("rows", [])):
                        if isinstance(item, dict):
                            idx = item.get("row_idx") if isinstance(item.get("row_idx"), int) else (len(collected) + j)
                            if idx not in seen_indices:
                                seen_indices.add(idx)
                                collected.append(item)
            sampling_strategy = "full_split" if (num_rows_total is not None and num_rows_total <= limit) else "head_only"
        else:
            slices = compute_stratified_offsets(num_rows_total, limit=limit)
            sampling_strategy = "stratified_3pt"
            partial_http_errors = []  # type: List[int]
            for off, length in slices[1:]:
                time.sleep(_POLITE_CHUNK_DELAY_SECS)
                rc_s, obj_s = http_get_json("%s&offset=%d&length=%d" % (base_rows_url, off, length))
                if rc_s != 200 or not isinstance(obj_s, dict):
                    partial_http_errors.append(rc_s)
                    continue
                sampled_offsets.append(off)
                for j, item in enumerate(obj_s.get("rows", [])):
                    if isinstance(item, dict):
                        idx = item.get("row_idx") if isinstance(item.get("row_idx"), int) else (off + j)
                        if idx not in seen_indices:
                            seen_indices.add(idx)
                            collected.append(item)
    else:
        partial_http_errors = []

    report = analyze_rows(
        collected,
        dataset_id,
        card_text=card_text,
        num_rows_total=num_rows_total,
    )
    report["likes"] = likes
    report["downloads"] = downloads
    report["license"] = lic
    report["last_modified"] = last_modified
    report["split_scanned"] = "%s/%s" % (cfg_raw, split_raw)
    report["sampling_strategy"] = sampling_strategy
    report["sampled_offsets"] = sampled_offsets
    if stratified and limit >= 3 and num_rows_total is not None and num_rows_total > limit and partial_http_errors:
        uniq_codes = sorted(set(partial_http_errors))
        report.setdefault("notes", []).append(
            "Partial stratified fetch HTTP errors encountered: %s"
            % ",".join(str(c) for c in partial_http_errors)
        )
        for code in uniq_codes:
            if code == 501:
                flag = "PARTIAL_ROWS_HTTP_501"
                if flag not in report.setdefault("flags", []):
                    report["flags"].append(flag)
    return report
