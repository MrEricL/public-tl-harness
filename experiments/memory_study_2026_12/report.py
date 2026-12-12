"""Recompute study metrics and build an offline reader for the 40 authored pairs."""

from __future__ import annotations

import argparse
import json
from itertools import count
from pathlib import Path

from .efficiency import verify as efficiency
from .original import verify as original
from .pilots import verify as pilots
from .senses import verify as senses

ROOT = Path(__file__).parent


def read(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def scorecard(cases):
    chapters = original.verify(read("original/november.json"))
    costs = read("efficiency/counts.json")
    comparison = efficiency.verify(costs)
    comparison["estimated_cost"] = {k: float(v) for k, v in comparison["estimated_cost"].items()}
    comparison["blind_preference"] = costs["blind_preference"]
    ambiguity, changes = senses.summary(cases)
    pilot = read("pilots/counts.json")
    models = []
    for key, readers in pilot["comparisons"].items():
        for reader, block in readers.items():
            a, b, matched, terms = pilots.score(block, pilot["scored_chapters_per_novel"])
            models.append(dict(comparison=pilots.LABELS[key], reader=reader, baseline=a,
                               treatment=b, matched=matched, terms=terms))
    usage = pilot["deepseek_usage"]
    history = {}
    for strategy, arm in usage["arms"].items():
        observed, uncached = pilots.cost(arm, usage["off_peak_microdollars_per_million_tokens"])
        history[strategy] = dict(input_tokens=arm["inputs"], observed=observed, uncached=uncached)
    return dict(chapters=chapters, efficiency=comparison, ambiguity=ambiguity, changes=changes,
                development=models, history=history, reported=read("reported.json"))


def html(scores, cases):
    # Keep all model text inert, even if a new example contains closing HTML tags.
    examples = []
    for case in cases:
        hits = {}
        for arm in senses.ARMS:
            kept, copied = senses.outcome(case, arm)
            hits[arm] = {"fixed": kept, "free": copied}
        linked = hits["linked"]
        examples.append({**case, "hits": hits, "passed": linked["fixed"] and not linked["free"]})
    payload = json.dumps(dict(scores=scores, cases=examples), ensure_ascii=False, allow_nan=False)
    template = (ROOT / "report.html").read_text(encoding="utf-8")
    return template.replace("<!--DATA-->", payload.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--html", type=Path, help="Write a new self-contained HTML file.")
    mode.add_argument("--json", action="store_true", help="Print machine-readable aggregate results.")
    args = parser.parse_args()
    cases = read("senses/cases.json")
    scores = scorecard(cases)
    if args.json:
        print(json.dumps(scores, indent=2, ensure_ascii=False, allow_nan=False))
        return
    dest = args.html or Path("runs/translation-results.html")
    dest.parent.mkdir(parents=True, exist_ok=True)
    page = html(scores, cases)
    for number in count(1):
        target = dest if number == 1 else dest.with_name(f"{dest.stem}-{number}{dest.suffix}")
        try:
            with target.open("x", encoding="utf-8") as out:
                out.write(page)
        except FileExistsError:
            if args.html is not None:
                parser.error(f"{dest} already exists. Choose a new path with --html.")
            continue
        print(f"Open {target.resolve().as_uri()}")
        return


if __name__ == "__main__":
    main()
