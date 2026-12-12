"""Score the saved translations of invented name/ordinary-word pairs. No API needed."""
import argparse
import json
from pathlib import Path
import re

ARMS = ("none", "current", "scope", "linked")


def contains(name, text):
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I) is not None


def outcome(case, arm):
    named, ordinary = (case[arm][use] for use in ("fixed", "free"))
    if not named.strip() or not ordinary.strip():
        raise ValueError("Incomplete pair")
    return contains(case["target"], named), contains(case["target"], ordinary)


def summary(cases):
    if len(cases) != 40 or len({case["source"] for case in cases}) != 40:
        raise ValueError("Expected 40 different source expressions")
    for case in cases:
        if not case["target"].strip() or any(case[k].count(case["source"]) != 1
                                              for k in ("prior", "fixed", "free")):
            raise ValueError("Each passage must have exactly one occurrence of the source expression")
    results, successes = {}, {}
    for arm in ARMS:
        pairs = [outcome(r, arm) for r in cases]
        successes[arm] = {i for i, (kept, leaked) in enumerate(pairs) if kept and not leaked}
        results[arm] = dict(kept=sum(k for k, _ in pairs), copied=sum(c for _, c in pairs),
                            passed=len(successes[arm]))
    delta = dict(gained=len(successes["linked"] - successes["current"]),
                 lost=len(successes["current"] - successes["linked"]))
    return results, delta


def example(cases, number):
    row = cases[number - 1]
    print(f"\n{row['source']} → {row['target']}   Earlier use: {row['prior']}")
    for use in ("fixed", "free"):
        print(f"\n{row[use]}")
        for arm in ("current", "linked"):
            print(f"  {arm:8} {row[arm][use]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(1, 41), metavar="1..40", default=3)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    results, delta = summary(cases)
    print("Out of 40 pairs        Kept name   Copied into ordinary use   Passed both")
    for arm, r in results.items():
        print(f"{arm:21} {r['kept']:>10} {r['copied']:>26} {r['passed']:>13}")
    print(f"Linked vs current: {delta['gained']} gains and {delta['lost']} losses.")
    example(cases, args.case)


if __name__ == "__main__":
    main()
