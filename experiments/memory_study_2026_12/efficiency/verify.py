"""Recompute the December names-only and one-call results from anonymous evidence."""

from decimal import Decimal
import json
from pathlib import Path
import random


def mean(values):
    return sum(values) / len(values)


def paired_rates(study, columns, left, right):
    groups = []
    for novel in study["groups"]:
        pairs = []
        for row in novel:
            if len(row) != columns * 2 or any(type(value) is not int for value in row):
                raise ValueError("Expected one pair of integer counts per arm for each term.")
            for valid, modal in zip(row[::2], row[1::2]):
                if not (0 <= modal <= valid <= 20 and bool(modal) == bool(valid)):
                    raise ValueError("Invalid modal or valid count.")
            a, a_mode = row[left * 2:left * 2 + 2]
            b, b_mode = row[right * 2:right * 2 + 2]
            if a >= 2 and b >= 2:
                pairs.append((1 - a_mode / a, 1 - b_mode / b))
        if not pairs:
            raise ValueError("Every novel must have comparable terms.")
        groups.append(pairs)
    return groups


def comparison(study, columns, left, right, seed, *, interval_for):
    groups = paired_rates(study, columns, left, right)

    def levels(sample):
        return tuple(mean([mean([row[i] for row in novel]) for novel in sample]) for i in range(2))

    def statistic(sample):
        baseline, treated = levels(sample)
        if interval_for == "difference":
            return treated - baseline
        return 1 - treated / baseline if baseline else None

    rng = random.Random(seed)
    draws = (statistic([[rng.choice(novel) for _ in novel] for novel in groups])
             for _ in range(4000))
    intervals = sorted(draw for draw in draws if draw is not None)
    a, b = levels(groups)
    return dict(
        baseline=a,
        treatment=b,
        relative_decrease=1 - b / a,
        difference=b - a,
        interval=tuple(intervals[int(len(intervals) * quantile)] for quantile in (0.025, 0.975)),
        paired_terms=sum(map(len, groups)),
    )


def estimated_cost(data):
    input_price = Decimal(data["input_usd_per_million"])
    output_price = Decimal(data["output_usd_per_million"])

    def total(row):
        if any(type(row[key]) is not int or row[key] < 1
               for key in ("chapters", "attempts", "input_tokens", "output_tokens")):
            raise ValueError("Expected positive integer generation usage.")
        if row["attempts"] < row["chapters"]:
            raise ValueError("There must be at least one model attempt per covered chapter.")
        return (input_price * row["input_tokens"] + output_price * row["output_tokens"]) / 1_000_000

    extract, translate, combined = (data[op] for op in ("extract", "translate", "combined"))
    extract_cost, translate_cost, combined_cost = (total(op) for op in (extract, translate, combined))
    # Match the archived reporting convention: round each cost component to the
    # nearest millionth of a dollar before adding the extraction and writer rates.
    precision = Decimal("0.000001")
    def per_chapter(component, chapters):
        return (component / chapters).quantize(precision)

    two_calls = (per_chapter(extract_cost, extract["chapters"])
                 + per_chapter(translate_cost, translate["chapters"]))
    one_call = per_chapter(combined_cost, combined["chapters"])
    full_two_calls = extract_cost + translate_cost
    return dict(
        two_call_rate=two_calls, one_call_rate=one_call,
        rate_decrease=1 - one_call / two_calls,
        two_call_total=full_two_calls, one_call_total=combined_cost,
        total_decrease=1 - combined_cost / full_two_calls,
    )


def verify(data):
    first = data["names_only_validation"]
    second = data["cheaper_memory"]
    if (first["assigned_chapters"], first["retained_chapters"], len(first["groups"])) != (60, 58, 3):
        raise ValueError("Expected 58 retained of 60 chapters from three novels in the first study.")
    if (second["assigned_chapters"], second["retained_chapters"], len(second["groups"])) != (40, 40, 2):
        raise ValueError("Expected 40 retained chapters from two novels in the second study.")
    decisions = data["blind_preference"]
    if (any(type(n) is not int or n < 0 for n in decisions.values())
            or sum(decisions.values()) != second["retained_chapters"]):
        raise ValueError("Blind preferences do not reconcile with the evaluated chapter count.")
    delivery = data["delivery"]
    if (len(delivery) != 2 or delivery[0][1] != delivery[1][1]
            or any(type(n) is not int for row in delivery for n in row)
            or any(not 0 <= delivered <= opportunities or not opportunities
                   for delivered, opportunities in delivery)):
        raise ValueError("Delivery must use the same positive source-opportunity denominator in both arms.")

    return {
        "names_only_validation": comparison(first, 2, 0, 1, 20261205, interval_for="relative"),
        "names_only_confirmation": comparison(second, 3, 0, 1, 20261206, interval_for="relative"),
        "one_call": comparison(second, 3, 1, 2, 20261206, interval_for="difference"),
        # A retrospective comparison. The original candidate test used the two-call baseline.
        "chapter_alone_vs_one_call": comparison(second, 3, 0, 2, 20261206, interval_for="relative"),
        "estimated_cost": estimated_cost(data["cost"]),
        "delivery": [delivered / opportunities for delivered, opportunities in delivery],
    }


def main():
    data = json.loads(Path(__file__).with_name("counts.json").read_text(encoding="utf-8"))
    results = verify(data)
    for key in ("names_only_validation", "names_only_confirmation"):
        result = results[key]
        print(f"{key}: {result['baseline']:.2%} → {result['treatment']:.2%}, "
              f"{result['relative_decrease']:.2%} lower ({result['paired_terms']} paired terms)")
        low, high = result["interval"]
        print(f"  Paired reduction interval [{low:.2%}, {high:.2%}]")
    extra = results["chapter_alone_vs_one_call"]
    print(f"Chapter alone vs one call (retrospective): {extra['baseline']:.2%} → "
          f"{extra['treatment']:.2%}, {extra['relative_decrease']:.2%} lower "
          f"({extra['paired_terms']} paired terms)")
    result = results["one_call"]
    low, high = result["interval"]
    print(f"One call: {result['baseline']:.2%} → {result['treatment']:.2%} inconsistency, "
          f"{result['difference'] * 100:+.2f} pp [{low * 100:+.2f}, {high * 100:+.2f}]")
    cost = results["estimated_cost"]
    print(f"Estimated per-chapter run rate: ${cost['two_call_rate']:.6f} → "
          f"${cost['one_call_rate']:.6f} ({cost['rate_decrease']:.1%} lower)")
    print(f"Estimated generation total with lead-in: ${cost['two_call_total']:.6f} → "
          f"${cost['one_call_total']:.6f} ({cost['total_decrease']:.1%} lower)")
    baseline_delivery, one_call_delivery = results["delivery"]
    print(f"Tracked name appearances that received a memory line: "
          f"{baseline_delivery:.1%} → {one_call_delivery:.1%}")
    blind = data["blind_preference"]
    print(f"Blind model preference: {blind['two_call']} two-call vs "
          f"{blind['one_call']} one-call ({blind['tie']} ties, {blind['unavailable']} unavailable)")


if __name__ == "__main__":
    main()
