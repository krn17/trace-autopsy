"""Self-contained static HTML scorecard generator (zero external CDNs/trackers).

Renders structural JSON outputs from TraceAutopsy into a light editorial,
filterable, sortable HTML5 page suitable for GitHub Pages (docs/index.html).
"""

import html
import re
from typing import Any, Dict, List, Optional

_SAFE_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_num(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return "n/a"
    if isinstance(val, int):
        return "{:,}".format(val)
    if isinstance(val, float):
        return "{:.2f}".format(val)
    return _esc(val)


def _fmt_pct(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return "{:.1f}%".format(float(val))
    except (TypeError, ValueError):
        return "n/a"


def _fmt_ratio(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return "{:.3f}".format(float(val))
    except (TypeError, ValueError):
        return "n/a"


def _verdict_bucket(verdict: str) -> str:
    if verdict == "CLEAN_PASS":
        return "clean"
    if verdict == "FLAGGED_HAZARD":
        return "flagged"
    return "error"


def _verdict_label(verdict: str) -> str:
    if verdict == "CLEAN_PASS":
        return "Clean Pass"
    if verdict == "FLAGGED_HAZARD":
        return "Flagged"
    return "Schema Error"


def _sort_num(val: Any, default: float = -1.0) -> str:
    if val is None or isinstance(val, bool):
        return "{:.6f}".format(default)
    try:
        return "{:.6f}".format(float(val))
    except (TypeError, ValueError):
        return "{:.6f}".format(default)


def _render_flag_pills(flags: List[str]) -> str:
    if not flags:
        return '<span class="pill pill-muted">none</span>'
    parts = []  # type: List[str]
    for f in flags:
        cls = "pill-warn"
        if f.startswith(
            (
                "EMPTY_REASONING",
                "SHORT_TRUNCATED_COT",
                "SUMMARY_NOTES_COT",
                "PREFIX_DUP_TRAP",
                "LOW_VISIBLE_TO_BILLED_RATIO",
                "TRAINING_INADMISSIBLE",
                "EVAL_CANARY_PRESENT",
                "CARD_ROW_COUNT_DRIFT",
                "VERIFIER_MATH_FN",
            )
        ):
            cls = "pill-flag"
        elif f.startswith(("SCHEMA_OR_SERVER", "ROWS_HTTP", "PARTIAL_ROWS_HTTP", "NO_ROWS")):
            cls = "pill-err"
        parts.append('<span class="pill %s">%s</span>' % (cls, _esc(f)))
    return " ".join(parts)


def _render_dataset_cell(row: Dict[str, Any]) -> str:
    ds_id = str(row.get("dataset") or "")
    split = row.get("split_scanned")
    offsets = row.get("sampled_offsets")
    notes = row.get("notes") or []
    strategy = row.get("sampling_strategy") or ""

    if _SAFE_DATASET_ID_RE.match(ds_id):
        link = '<a href="https://huggingface.co/datasets/%s" target="_blank" rel="noopener noreferrer">%s</a>' % (
            _esc(ds_id),
            _esc(ds_id),
        )
    else:
        link = '<span class="ds-text">%s</span>' % _esc(ds_id)

    sub_parts = []  # type: List[str]
    if split:
        sub_parts.append(_esc(split))
    if strategy:
        sub_parts.append(_esc(strategy))
    if isinstance(offsets, list) and offsets:
        sub_parts.append("offsets: " + ",".join(str(int(x)) for x in offsets if isinstance(x, int)))
    if row.get("error"):
        sub_parts.append("err: " + _esc(str(row["error"])[:90]))
    if notes:
        sub_parts.append(_esc(str(notes[0])[:110]))

    sub_html = '<div class="ds-sub">%s</div>' % " | ".join(sub_parts) if sub_parts else ""
    return '<div class="ds-name">%s</div>%s' % (link, sub_html)


def _render_rows_cell(row: Dict[str, Any]) -> str:
    total = row.get("num_rows_total")
    claimed = row.get("card_claimed_rows")
    ratio = row.get("card_vs_api_ratio")
    out = _fmt_num(total)
    if claimed:
        tag = "card: %s" % _fmt_num(claimed)
        if ratio is not None:
            tag += " (%.2fx)" % float(ratio)
        out += '<div class="ds-sub">%s</div>' % _esc(tag)
    return out


def _render_schema_cell(schema_kind: str) -> str:
    cls = "pill-muted"
    if schema_kind == "multi_agent_episode":
        cls = "pill-info"
    elif schema_kind == "task_bundle":
        cls = "pill-warn"
    return '<span class="pill %s">%s</span>' % (cls, _esc(schema_kind or "unknown"))


def _render_vis_cell(row: Dict[str, Any]) -> str:
    total_ratio = row.get("visible_total_to_billed_ratio")
    reas_ratio = row.get("visible_to_billed_ratio")
    n_s = row.get("visible_to_billed_samples") or 0
    if total_ratio is None and reas_ratio is None:
        return "n/a"
    main = _fmt_ratio(total_ratio if total_ratio is not None else reas_ratio)
    sub = "reas: %s, n=%d" % (_fmt_ratio(reas_ratio), int(n_s))
    return '%s<div class="ds-sub">%s</div>' % (main, _esc(sub))


def render_html_scorecard(
    payload: Dict[str, Any],
    title: str = "TraceAutopsy: Reasoning Dataset Hygiene Scorecard",
) -> str:
    """Render a self-contained static HTML5 scorecard from a TraceAutopsy JSON dict."""
    results = payload.get("results", [])
    if not isinstance(results, list):
        results = []
    version = str(payload.get("version") or "1.0.0")
    generated_at = str(payload.get("generated_at") or payload.get("scan_date") or "")

    total_ds = len(results)
    n_flagged = sum(1 for r in results if isinstance(r, dict) and r.get("verdict") == "FLAGGED_HAZARD")
    n_clean = sum(1 for r in results if isinstance(r, dict) and r.get("verdict") == "CLEAN_PASS")
    n_error = total_ds - n_flagged - n_clean
    total_rows_sampled = sum(
        int(r.get("sampled") or 0) for r in results if isinstance(r, dict) and isinstance(r.get("sampled"), int)
    )

    body_rows = []  # type: List[str]
    for r in results:
        if not isinstance(r, dict):
            continue
        verdict = str(r.get("verdict") or "SCHEMA_OR_SERVER_ERROR")
        bucket = _verdict_bucket(verdict)
        v_cls = "pill-clean" if bucket == "clean" else ("pill-flag" if bucket == "flagged" else "pill-err")
        ds_id = str(r.get("dataset") or "")
        flags = [str(f) for f in (r.get("flags") or [])]
        search_blob = (ds_id + " " + " ".join(flags) + " " + str(r.get("schema_kind") or "")).lower()
        last_mod = str(r.get("last_modified") or "n/a")
        lic = str(r.get("license") or "unknown")
        schema_kind = str(r.get("schema_kind") or "unknown")
        med_rtok = r.get("median_approx_reasoning_tok")
        if med_rtok is None:
            med_rtok = r.get("median_reasoning_tok")
        vis_sort = r.get("visible_total_to_billed_ratio")
        if vis_sort is None:
            vis_sort = r.get("visible_to_billed_ratio")

        tr = (
            '<tr data-bucket="%s" data-search="%s">'
            '<td data-sort="%s">%s</td>'
            '<td data-sort="%s" class="mono nowrap">%s</td>'
            '<td data-sort="%s" class="mono nowrap">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%s" class="num mono">%s</td>'
            '<td data-sort="%d">%s</td>'
            '<td data-sort="%s" class="nowrap"><span class="pill %s">%s</span></td>'
            '</tr>'
        ) % (
            _esc(bucket),
            _esc(search_blob),
            _esc(ds_id.lower()),
            _render_dataset_cell(r),
            _esc(last_mod),
            _esc(last_mod),
            _esc(lic.lower()),
            _esc(lic),
            _sort_num(r.get("num_rows_total")),
            _render_rows_cell(r),
            _esc(schema_kind),
            _render_schema_cell(schema_kind),
            _sort_num(r.get("sampled"), 0.0),
            _fmt_num(r.get("sampled") or 0),
            _sort_num(med_rtok),
            _fmt_num(med_rtok),
            _sort_num(r.get("empty_reasoning_pct")),
            _fmt_pct(r.get("empty_reasoning_pct")),
            _sort_num(r.get("short_reasoning_lt300_pct")),
            _fmt_pct(r.get("short_reasoning_lt300_pct")),
            _sort_num(r.get("summary_notes_pct")),
            _fmt_pct(r.get("summary_notes_pct")),
            _sort_num(r.get("prefix_dup_pct")),
            _fmt_pct(r.get("prefix_dup_pct")),
            _sort_num(r.get("loop_12gram_pct")),
            _fmt_pct(r.get("loop_12gram_pct")),
            _sort_num(vis_sort),
            _render_vis_cell(r),
            len(flags),
            _render_flag_pills(flags),
            _esc(bucket),
            v_cls,
            _esc(_verdict_label(verdict)),
        )
        body_rows.append(tr)

    gen_line = ("Scan date: %s | " % _esc(generated_at)) if generated_at else ""
    table_html = "\n".join(body_rows)

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --paper: #faf9f6;
    --surface: #ffffff;
    --ink: #171714;
    --muted: #5a5850;
    --line: #e2dfd7;
    --clean-fg: #185c37;
    --clean-bg: #e7f4ec;
    --flag-fg: #94291d;
    --flag-bg: #fbeae8;
    --warn-fg: #7a4f00;
    --warn-bg: #fdf3dc;
    --err-fg: #4a3f5c;
    --err-bg: #efeaf6;
    --info-fg: #1a4b6e;
    --info-bg: #e6f0f7;
    --accent: #1d4e47;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1440px;
    margin: 0 auto;
    padding: 36px 24px 56px;
  }}
  header {{
    border-bottom: 1px solid var(--line);
    padding-bottom: 20px;
    margin-bottom: 24px;
  }}
  .eyebrow {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 8px;
  }}
  h1 {{
    font-family: ui-serif, Georgia, Cambria, "Times New Roman", serif;
    font-size: 32px;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin: 0 0 8px;
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 15px;
    max-width: 820px;
    margin: 0;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 14px 16px;
  }}
  .kpi-label {{
    font-size: 12px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 26px;
    font-weight: 600;
    margin-top: 2px;
  }}
  .kpi-flag .kpi-val {{ color: var(--flag-fg); }}
  .kpi-clean .kpi-val {{ color: var(--clean-fg); }}
  .kpi-err .kpi-val {{ color: var(--err-fg); }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }}
  .btn-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .filter-btn {{
    appearance: none;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 7px 13px;
    font-size: 13px;
    font-weight: 500;
    color: var(--ink);
    cursor: pointer;
  }}
  .filter-btn:hover {{
    border-color: var(--ink);
  }}
  .filter-btn.active {{
    background: var(--ink);
    color: var(--surface);
    border-color: var(--ink);
  }}
  .search-input {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 7px 12px;
    font-size: 13px;
    min-width: 240px;
    color: var(--ink);
  }}
  .table-wrap {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  thead th {{
    position: sticky;
    top: 0;
    background: #f3f1eb;
    border-bottom: 1px solid var(--line);
    padding: 10px 10px;
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }}
  thead th.num {{ text-align: right; }}
  thead th .arrow {{ margin-left: 4px; opacity: 0.45; }}
  thead th.sort-asc .arrow::after {{ content: "▲"; opacity: 1; }}
  thead th.sort-desc .arrow::after {{ content: "▼"; opacity: 1; }}
  thead th:not(.sort-asc):not(.sort-desc) .arrow::after {{ content: "↕"; }}
  tbody td {{
    padding: 10px 10px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr:hover {{ background: #fbfaf7; }}
  .num {{ text-align: right; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
  .nowrap {{ white-space: nowrap; }}
  .ds-name a {{
    color: var(--accent);
    text-decoration: none;
    font-weight: 600;
  }}
  .ds-name a:hover {{ text-decoration: underline; }}
  .ds-text {{ font-weight: 600; }}
  .ds-sub {{
    color: var(--muted);
    font-size: 11px;
    margin-top: 2px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .pill {{
    display: inline-block;
    border-radius: 4px;
    padding: 2px 6px;
    margin: 1px 2px 1px 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    font-weight: 500;
    white-space: nowrap;
  }}
  .pill-clean {{ color: var(--clean-fg); background: var(--clean-bg); }}
  .pill-flag {{ color: var(--flag-fg); background: var(--flag-bg); }}
  .pill-warn {{ color: var(--warn-fg); background: var(--warn-bg); }}
  .pill-err {{ color: var(--err-fg); background: var(--err-bg); }}
  .pill-info {{ color: var(--info-fg); background: var(--info-bg); }}
  .pill-muted {{ color: var(--muted); background: #f0eee8; }}
  .count-note {{
    font-size: 12px;
    color: var(--muted);
    margin: 8px 0 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .method {{
    margin-top: 32px;
    padding: 22px 24px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
  }}
  .method h2 {{
    font-family: ui-serif, Georgia, Cambria, "Times New Roman", serif;
    font-size: 20px;
    margin: 0 0 10px;
  }}
  .method ul {{
    margin: 0;
    padding-left: 20px;
    font-size: 14px;
    color: var(--ink);
  }}
  .method li {{ margin-bottom: 6px; }}
  footer {{
    margin-top: 24px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    justify-content: space-between;
  }}
  footer a {{ color: var(--accent); text-decoration: none; }}
  footer a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <p class="eyebrow">TraceAutopsy v{version} | {gen_line}Structural Metrics Only</p>
    <h1>{title}</h1>
    <p class="subtitle">
      Deterministic, zero-GPU hygiene scan of public HuggingFace reasoning datasets.
      No model reasoning or answer text is stored or mirrored; every value below is a structural
      count, percentage, ratio, or flag derived from sampled rows.
    </p>
  </header>

  <section class="kpis" aria-label="Summary metrics">
    <div class="kpi"><div class="kpi-label">Datasets Scanned</div><div class="kpi-val">{total_ds}</div></div>
    <div class="kpi kpi-flag"><div class="kpi-label">Flagged Hazard</div><div class="kpi-val">{n_flagged}</div></div>
    <div class="kpi kpi-clean"><div class="kpi-label">Clean Pass</div><div class="kpi-val">{n_clean}</div></div>
    <div class="kpi kpi-err"><div class="kpi-label">Schema / Server Err</div><div class="kpi-val">{n_error}</div></div>
    <div class="kpi"><div class="kpi-label">Total Rows Sampled</div><div class="kpi-val">{total_rows_sampled}</div></div>
  </section>

  <div class="controls">
    <div class="btn-group" role="group" aria-label="Filter datasets">
      <button type="button" class="filter-btn active" data-filter="all">All ({total_ds})</button>
      <button type="button" class="filter-btn" data-filter="flagged">Flagged ({n_flagged})</button>
      <button type="button" class="filter-btn" data-filter="clean">Clean ({n_clean})</button>
      <button type="button" class="filter-btn" data-filter="error">Errors ({n_error})</button>
    </div>
    <input type="search" id="searchBox" class="search-input" placeholder="Filter by dataset or flag..." aria-label="Filter by dataset or flag">
  </div>

  <div class="table-wrap">
    <table id="scoreTable">
      <thead>
        <tr>
          <th data-type="text">Dataset <span class="arrow"></span></th>
          <th data-type="text">Last Mod <span class="arrow"></span></th>
          <th data-type="text">License <span class="arrow"></span></th>
          <th data-type="num" class="num">Rows (API / Card) <span class="arrow"></span></th>
          <th data-type="text">Schema <span class="arrow"></span></th>
          <th data-type="num" class="num">n <span class="arrow"></span></th>
          <th data-type="num" class="num">Med Approx Reas Tok <span class="arrow"></span></th>
          <th data-type="num" class="num">Empty Reas <span class="arrow"></span></th>
          <th data-type="num" class="num">Short &lt;300 <span class="arrow"></span></th>
          <th data-type="num" class="num">Summary Notes <span class="arrow"></span></th>
          <th data-type="num" class="num">Prefix Dup <span class="arrow"></span></th>
          <th data-type="num" class="num">12-gram Loop <span class="arrow"></span></th>
          <th data-type="num" class="num">Vis / Billed <span class="arrow"></span></th>
          <th data-type="num">Flags <span class="arrow"></span></th>
          <th data-type="text">Verdict <span class="arrow"></span></th>
        </tr>
      </thead>
      <tbody>
{table_html}
      </tbody>
    </table>
  </div>
  <p class="count-note" id="visibleCount">Showing {total_ds} of {total_ds} datasets.</p>

  <section class="method">
    <h2>Methodology &amp; Limitations</h2>
    <ul>
      <li><strong>Approximate token counts:</strong> <code>approx_reasoning_tok</code> is computed as <code>round(len(text) / 4)</code>. It is a fast tokenizer-free heuristic, not an exact tokenizer count.</li>
      <li><strong>Stratified sampling:</strong> Default scans sample across three offsets (head, midpoint, tail) to reduce head-sort bias. Bounded samples still carry sampling uncertainty (for <code>n=60</code>, worst-case binomial margin of error is roughly +/-12.9 percentage points at 95% confidence, narrower near 0% and 100%).</li>
      <li><strong>Schema-aware handling:</strong> Multi-agent episode datasets (<code>schema_kind=multi_agent_episode</code>) relax separated reasoning-field checks and deduplicate prefixes by <code>(problem_id, agent/turn)</code> so distinct agents solving the same task are not falsely flagged. Task-bundle registries (<code>schema_kind=task_bundle</code>) skip chain-of-thought length checks while keeping admissibility, canary, and benchmark-mention checks active.</li>
      <li><strong>Visible-to-billed ratio:</strong> When billed token fields (<code>output_tokens</code>, <code>completion_tokens</code>, <code>billed_tokens</code>, or <code>reasoning_tokens</code>) exist, the table reports total visible approx tokens divided by billed tokens (and reasoning-only ratio below it).</li>
      <li><strong>Dates &amp; framing:</strong> The <em>Last Mod</em> column reflects HuggingFace repository metadata so older datasets are shown with their actual dates. Automated flags are triage signals for manual review, not allegations of misconduct.</li>
      <li><strong>ToS &amp; privacy:</strong> TraceAutopsy outputs contain zero verbatim prompts, reasoning traces, or answers.</li>
    </ul>
  </section>

  <footer>
    <span>Apache-2.0 License | Karan S., Sunday Systems</span>
    <span>
      <a href="https://github.com/krn17/trace-autopsy" target="_blank" rel="noopener noreferrer">GitHub</a> |
      <a href="https://sun.day" target="_blank" rel="noopener noreferrer">sun.day</a> |
      <a href="https://orcid.org/0009-0001-9422-5934" target="_blank" rel="noopener noreferrer">ORCID</a>
    </span>
  </footer>
</div>

<script>
(function () {{
  var activeFilter = "all";
  var searchBox = document.getElementById("searchBox");
  var buttons = document.querySelectorAll(".filter-btn");
  var table = document.getElementById("scoreTable");
  var tbody = table.querySelector("tbody");
  var headers = table.querySelectorAll("thead th");
  var visibleCount = document.getElementById("visibleCount");
  var sortCol = -1;
  var sortAsc = true;

  function applyFilters() {{
    var q = (searchBox.value || "").trim().toLowerCase();
    var rows = tbody.querySelectorAll("tr");
    var shown = 0;
    for (var i = 0; i < rows.length; i++) {{
      var r = rows[i];
      var bucket = r.getAttribute("data-bucket") || "";
      var blob = r.getAttribute("data-search") || "";
      var matchBucket = activeFilter === "all" || bucket === activeFilter;
      var matchQuery = !q || blob.indexOf(q) !== -1;
      var show = matchBucket && matchQuery;
      r.style.display = show ? "" : "none";
      if (show) shown++;
    }}
    visibleCount.textContent = "Showing " + shown + " of " + rows.length + " datasets.";
  }}

  for (var b = 0; b < buttons.length; b++) {{
    buttons[b].addEventListener("click", function () {{
      for (var k = 0; k < buttons.length; k++) {{
        buttons[k].classList.remove("active");
      }}
      this.classList.add("active");
      activeFilter = this.getAttribute("data-filter") || "all";
      applyFilters();
    }});
  }}
  searchBox.addEventListener("input", applyFilters);

  for (var h = 0; h < headers.length; h++) {{
    (function (colIdx, th) {{
      th.addEventListener("click", function () {{
        var dtype = th.getAttribute("data-type") || "text";
        if (sortCol === colIdx) {{
          sortAsc = !sortAsc;
        }} else {{
          sortCol = colIdx;
          sortAsc = dtype === "text";
        }}
        for (var j = 0; j < headers.length; j++) {{
          headers[j].classList.remove("sort-asc", "sort-desc");
        }}
        th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
        var rowsArr = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        rowsArr.sort(function (a, b) {{
          var av = a.children[colIdx].getAttribute("data-sort") || "";
          var bv = b.children[colIdx].getAttribute("data-sort") || "";
          var cmp;
          if (dtype === "num") {{
            cmp = parseFloat(av) - parseFloat(bv);
          }} else {{
            cmp = av.localeCompare(bv);
          }}
          return sortAsc ? cmp : -cmp;
        }});
        for (var m = 0; m < rowsArr.length; m++) {{
          tbody.appendChild(rowsArr[m]);
        }}
      }});
    }})(h, headers[h]);
  }}
}})();
</script>
</body>
</html>
""".format(
        title=_esc(title),
        version=_esc(version),
        gen_line=gen_line,
        total_ds=total_ds,
        n_flagged=n_flagged,
        n_clean=n_clean,
        n_error=n_error,
        total_rows_sampled=total_rows_sampled,
        table_html=table_html,
    )
