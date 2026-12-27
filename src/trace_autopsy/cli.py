"""Command-line interface for TraceAutopsy."""

import argparse
import datetime
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

from . import __version__
from .detectors import analyze_rows, math_answers_equivalent
from .hf_client import scan_hf_dataset
from .render import render_html_scorecard


def _parse_split_overrides(items: Optional[List[str]]) -> Dict[str, Tuple[str, str]]:
    overrides = {}  # type: Dict[str, Tuple[str, str]]
    for raw in items or []:
        if "=" not in raw or "/" not in raw.split("=", 1)[1]:
            raise ValueError("Invalid --config-split value %r (expected owner/name=config/split)" % raw)
        ds, rest = raw.split("=", 1)
        cfg, sp = rest.split("/", 1)
        overrides[ds.strip()] = (cfg.strip(), sp.strip())
    return overrides


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def run_self_test() -> int:
    """Run built-in deterministic detector checks and Known-False Controls."""
    # 1. Math verifier equivalence + KFC
    assert math_answers_equivalent(r"\tfrac{2}{3}", r"\tfrac23")[0]
    assert math_answers_equivalent(r"\frac{100}{9}", "11.1")[0]
    assert not math_answers_equivalent(r"\frac{100}{9}", "11.8")[0], "KFC failed: 11.8 must not match 100/9"
    assert not math_answers_equivalent(r"\frac{100}{9}", "11.2")[0], "KFC failed: 11.2 must not match 100/9"
    assert not math_answers_equivalent("Yes", "No")[0], "KFC failed: Yes vs No"

    # 2. Poisoned SFT rows MUST trigger flags
    bad_rows = [
        {"messages": [{"role": "user", "content": "Same prompt prefix " * 10}, {"role": "assistant", "content": "Short"}]},
        {"messages": [{"role": "user", "content": "Same prompt prefix " * 10}, {"role": "assistant", "content": "Short"}]},
    ]
    bad_res = analyze_rows(bad_rows, "synthetic/poisoned_kfc")
    assert bad_res["verdict"] == "FLAGGED_HAZARD", bad_res
    assert any("EMPTY_REASONING" in f for f in bad_res["flags"]), bad_res
    assert any("PREFIX_DUP_TRAP" in f for f in bad_res["flags"]), bad_res

    # 3. Clean CoT rows MUST pass cleanly (negative control)
    good_cot = " ".join("derivation_%d_step_value" % i for i in range(420))
    good_rows = [
        {"problem": "Solve equation A", "solution": "<think>%s</think>\nFinal answer: 42" % good_cot},
        {"problem": "Solve equation B", "solution": "<think>%s</think>\nFinal answer: 7" % good_cot},
    ]
    good_res = analyze_rows(good_rows, "synthetic/clean_kfc")
    assert good_res["verdict"] == "CLEAN_PASS", good_res
    assert good_res["empty_reasoning_pct"] == 0.0, good_res

    # 4. Multi-agent episode rows sharing problem_id across distinct agents MUST pass cleanly
    ep_body = " ".join("step_output_%d" % i for i in range(500))
    ma_rows = [
        {
            "problem_id": "prob_001",
            "agent": "agent-001",
            "board_posts": 4,
            "messages": json.dumps([
                {"role": "user", "content": "Solve geometry problem"},
                {"role": "assistant", "content": ep_body, "tool_calls": [{"id": "t1"}]},
                {"role": "tool", "content": "ok"},
            ]),
        },
        {
            "problem_id": "prob_001",
            "agent": "agent-002",
            "board_posts": 6,
            "messages": json.dumps([
                {"role": "user", "content": "Solve geometry problem"},
                {"role": "assistant", "content": ep_body, "tool_calls": [{"id": "t2"}]},
                {"role": "tool", "content": "ok"},
            ]),
        },
    ]
    ma_res = analyze_rows(ma_rows, "synthetic/multi_agent_kfc")
    assert ma_res["schema_kind"] == "multi_agent_episode", ma_res
    assert ma_res["verdict"] == "CLEAN_PASS", ma_res

    # 5. Zero-leak check (no sentinel verbatim text in output JSON or HTML)
    sentinel = "TRACE_AUTOPSY_ZERO_LEAK_SENTINEL_83719"
    leak_res = analyze_rows(
        [{"prompt": sentinel, "reasoning": sentinel, "answer": sentinel}],
        "synthetic/leak_kfc",
    )
    assert sentinel not in json.dumps(leak_res)
    html_out = render_html_scorecard({"version": __version__, "results": [leak_res]})
    assert sentinel not in html_out

    print("SELF_TEST_AND_KFC_PASS: 100%")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="trace-autopsy",
        description="TraceAutopsy: Deterministic reasoning-dataset hygiene and forensics CLI.",
    )
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("selftest", help="Run built-in unit tests and Known-False Controls")

    sc = sub.add_parser("scan", help="Scan one or more public HuggingFace datasets")
    sc.add_argument("datasets", nargs="+", help="HuggingFace dataset IDs (owner/name)")
    sc.add_argument("--limit", type=int, default=60, help="Target rows to sample per dataset (default: 60)")
    samp = sc.add_mutually_exclusive_group()
    samp.add_argument(
        "--stratified",
        dest="stratified",
        action="store_true",
        help="Sample evenly across head, midpoint, and tail offsets (default)",
    )
    samp.add_argument(
        "--head-only",
        "--no-stratified",
        dest="stratified",
        action="store_false",
        help="Sample only from offset=0",
    )
    sc.set_defaults(stratified=True)
    sc.add_argument(
        "--config-split",
        action="append",
        default=[],
        help="Optional override owner/name=config/split (repeatable)",
    )
    sc.add_argument("--out-json", default=None, help="Optional path to write JSON scorecard")
    sc.add_argument("--out-html", default=None, help="Optional path to write static HTML scorecard")
    sc.add_argument("--title", default="TraceAutopsy: Reasoning Dataset Hygiene Scorecard", help="HTML title")

    rh = sub.add_parser("render-html", help="Render a TraceAutopsy JSON scorecard to static HTML")
    rh.add_argument("input_json", help="Path to TraceAutopsy JSON scorecard")
    rh.add_argument("--out", required=True, help="Output HTML file path")
    rh.add_argument("--title", default="TraceAutopsy: Reasoning Dataset Hygiene Scorecard", help="HTML title")

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        return run_self_test()

    if args.cmd == "scan":
        try:
            overrides = _parse_split_overrides(args.config_split)
        except ValueError as e:
            sys.stderr.write("error: %s\n" % e)
            return 1
        results = [
            scan_hf_dataset(
                ds,
                limit=args.limit,
                stratified=bool(args.stratified),
                split_override=overrides.get(ds),
            )
            for ds in args.datasets
        ]
        payload = {
            "version": __version__,
            "scan_date": datetime.datetime.utcnow().strftime("%Y-%m-%d"),
            "results": results,
        }
        if args.out_json:
            _ensure_parent(args.out_json)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
        if args.out_html:
            _ensure_parent(args.out_html)
            with open(args.out_html, "w", encoding="utf-8") as f:
                f.write(render_html_scorecard(payload, title=args.title))
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "render-html":
        with open(args.input_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        _ensure_parent(args.out)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(render_html_scorecard(payload, title=args.title))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
