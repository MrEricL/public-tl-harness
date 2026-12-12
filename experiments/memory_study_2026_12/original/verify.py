"""Recompute the original November exact-string estimates from anonymous counts."""

from collections import Counter
import json
import random
from pathlib import Path

ARMS = ("naive", "memory_only")
SEEDS = {"stage1": 20261103, "stage2": 20261111}
DRAWS = 4000
EXPECTED = {
    "stage1": {"chapter_alone": 0.2217, "story_memory": 0.0903, "relative_cut": 0.5927,
               "paired_terms": 120, "paired_difference": -0.1314, "better_same_worse": [44, 74, 2]},
    "stage2": {"chapter_alone": 0.2466, "story_memory": 0.1136, "relative_cut": 0.5394,
               "paired_terms": 119, "paired_difference": -0.1322, "better_same_worse": [54, 56, 9]},
}


def mean(values):
    return sum(values) / len(values)


def rate(total, modal_count):
    return 1 - modal_count / total if total >= 2 else None


def validate(block):
    if block["chapters"] != 60 or len(block["novels"]) != 3 or any(len(novel) != 40 for novel in block["novels"]):
        raise ValueError("Expected 60 assigned chapters and 40 inventory terms per novel, across three novels.")
    rows = [row for novel in block["novels"] for row in novel]
    for row in rows:
        if len(row) != 4 or any(type(value) is not int for value in row):
            raise ValueError("Every term must have two pairs of integer counts.")
        for total, modal in (row[:2], row[2:]):
            if not (0 <= modal <= total <= 20) or bool(modal) != bool(total):
                raise ValueError("Invalid modal or valid count.")
    source_opportunities = set()
    for index, arm in enumerate(ARMS):
        counts = block["coverage"][arm]
        if (counts.keys() - {"valid", "invalid", "omitted", "unavailable"}
                or any(type(value) is not int or value < 0 for value in counts.values())):
            raise ValueError("Invalid extraction coverage.")
        if counts.get("valid", 0) != sum(row[2 * index] for row in rows):
            raise ValueError("Valid counts do not reconcile with coverage.")
        delivered = block["delivered"].get(arm)
        if type(delivered) is not int or not 0 <= delivered <= block["chapters"]:
            raise ValueError("Invalid delivered chapter count.")
        source_opportunities.add(sum(counts.values()))
    if len(source_opportunities) != 1:
        raise ValueError("Setups must share the same source opportunities.")


def grouped_rates(block):
    validate(block)
    return [[(rate(*row[:2]), rate(*row[2:])) for row in novel] for novel in block["novels"]]


def column_means(groups):
    return [mean([mean([row[index] for row in novel if row[index] is not None])
                  for novel in groups]) for index in range(2)]


def paired_rates(groups):
    return [[(alone, memory) for alone, memory in novel if alone is not None and memory is not None]
            for novel in groups]


def interval(draws):
    values = sorted(draws)
    return [values[int(fraction * len(values))] for fraction in (0.025, 0.975)]


def summary(block, stage):
    groups = grouped_rates(block)
    pairs = paired_rates(groups)
    # Stage 1 reported paired levels. Stage 2 listed each arm's level with
    # its own eligible terms and separately reported the paired difference.
    alone, memory = column_means(pairs if stage == "stage1" else groups)
    paired_alone, paired_memory = column_means(pairs)
    differences = [memory_rate - alone_rate for novel in pairs for alone_rate, memory_rate in novel]
    draws, cuts = [], []
    rng = random.Random(SEEDS[stage])
    for _ in range(DRAWS):
        sample = [[rng.choice(novel) for _ in novel] for novel in pairs]
        sampled_alone, sampled_memory = column_means(sample)
        draws.append(sampled_memory - sampled_alone)
        if sampled_alone:
            cuts.append(1 - sampled_memory / sampled_alone)
    return {
        "chapter_alone": round(alone, 4),
        "story_memory": round(memory, 4),
        "relative_cut": round(1 - memory / alone, 4),
        "paired_terms": len(differences),
        "paired_difference": round(paired_memory - paired_alone, 4),
        "paired_difference_interval": [round(value, 4) for value in interval(draws)],
        "paired_cut_interval": [round(value, 4) for value in interval(cuts)] if stage == "stage1" else None,
        "better_same_worse": [
            sum(value < 0 for value in differences),
            sum(value == 0 for value in differences),
            sum(value > 0 for value in differences),
        ],
    }


def recurrence(block):
    """Count paired next appearances, separately from the original modal-rate metric."""
    groups = block["returns"]
    if len(groups) != len(block["novels"]):
        raise ValueError("Missing novel in return counts.")
    counts = Counter()
    distant = Counter()
    for group in groups:
        for distance in ("near", "distant"):
            row = group[distance]
            if (row.keys() - {"both", "alone_only", "memory_only", "neither", "unpaired"}
                    or any(type(n) is not int or n < 0 for n in row.values())):
                raise ValueError("Invalid return counts.")
            counts.update(row)
            if distance == "distant":
                distant.update(row)
    opportunities = sum(block["coverage"]["naive"].values())
    if counts.total() != opportunities - sum(map(len, block["novels"])):
        raise ValueError("Return counts must exclude one first appearance per term.")

    def report(row):
        return dict(paired=row.total() - row["unpaired"], unpaired=row["unpaired"],
                    kept_alone=row["both"] + row["alone_only"], kept_memory=row["both"] + row["memory_only"],
                    gains=row["memory_only"], losses=row["alone_only"])

    return {"all": report(counts), "distant": report(distant)}


def verify(data):
    outputs = {}
    for stage, expected in EXPECTED.items():
        results = summary(data[stage], stage)
        for key, value in expected.items():
            if results[key] != value:
                raise ValueError(f"Unexpected {stage} {key}: got {results[key]!r}, expected {value!r}.")
        results["returns"] = recurrence(data[stage])
        outputs[stage] = results
    return outputs


def main():
    path = Path(__file__).with_name("november.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    results = verify(data)
    for distance, label in (("all", "All returns"), ("distant", "At least four chapters apart")):
        total = Counter()
        for stage in results.values():
            total.update(stage["returns"][distance])
        n = total["paired"]
        print(f"{label} (exploratory): kept previous wording in {total['kept_alone']}/{n} → "
              f"{total['kept_memory']}/{n}, {total['gains']} gains, {total['losses']} losses, "
              f"{total['unpaired']} unpaired")
    for stage, result in results.items():
        low, high = result["paired_difference_interval"]
        print(f"{stage}: {result['chapter_alone']:.2%} → {result['story_memory']:.2%}, "
              f"{result['relative_cut']:.2%} fewer inconsistent renderings "
              f"({result['paired_terms']} paired terms)")
        print(f"  Paired difference {result['paired_difference'] * 100:+.2f} percentage points "
              f"[{low * 100:+.2f}, {high * 100:+.2f}]")
        if result["paired_cut_interval"]:
            low, high = result["paired_cut_interval"]
            print(f"  Paired relative reduction [{low:.2%}, {high:.2%}]")
        print(f"  Extraction coverage {data[stage]['coverage']}")


if __name__ == "__main__":
    main()
