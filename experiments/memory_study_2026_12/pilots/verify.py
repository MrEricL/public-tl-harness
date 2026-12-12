"""Recompute paired development comparisons using anonymous rendering counts."""

import json
from pathlib import Path
from statistics import mean

DATA = Path(__file__).with_name("counts.json")
LABELS = {
    "astra_list": "GPT-6 Astra alone → supplied list",
    "opus_list": "Claude Opus 5.5 alone → supplied list",
    "sonnet_list": "Claude Sonnet 5.5 alone → supplied list",
    "fable_list": "Claude Fable 5.2 alone → supplied list",
    "opus_file_agent": "Opus supplied list → continuous file agent",
    "deepseek_history_vs_list": "DeepSeek supplied list → full history",
    "deepseek_history_vs_one_call": "DeepSeek writer-generated list → full history",
}


def score(block, max_readings=5):
    """Weight terms within novels, then novels equally."""
    paired_rates = []
    novels = block["novel_groups"]
    if len(novels) != 3:
        raise ValueError("Each comparison must contain three novel groups.")
    for novel in novels:
        group = []
        for row in novel:
            if len(row) != 3 or any(type(value) is not int for value in row):
                raise ValueError("Each anonymous row must contain three integer counts.")
            total, before, after = row
            if not (1 <= before <= total <= max_readings and 1 <= after <= total):
                raise ValueError("Invalid common valid count or modal count.")
            if total >= 2:
                group.append((1 - before / total, 1 - after / total))
        if not group:
            raise ValueError("A novel has no eligible terms.")
        paired_rates.append(group)
    valid = sum(row[0] for novel in novels for row in novel)
    assigned = block["assigned_occurrences"]
    if type(assigned) is not int or assigned < valid:
        raise ValueError("Common valid occurrences exceed assigned coverage.")
    before, after = (mean(mean(row[column] for row in group) for group in paired_rates)
                     for column in (0, 1))
    return before, after, valid, sum(map(len, paired_rates))


def cost(usage, rates):
    """Return dollars at the documented off-peak rate, with and without cache."""
    if not 0 <= usage["cache_read"] <= usage["inputs"]:
        raise ValueError("Invalid input cache count.")
    uncached = usage["inputs"] - usage["cache_read"]
    output = usage["outputs"] * rates["output"]
    observed = uncached * rates["uncached_input"] + usage["cache_read"] * rates["cached_input"] + output
    no_cache = usage["inputs"] * rates["uncached_input"] + output
    return observed / 10**12, no_cache / 10**12


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for study, readers in data["comparisons"].items():
        print(LABELS[study])
        for reader, block in readers.items():
            before, after, valid, terms = score(block, data["scored_chapters_per_novel"])
            print(f"  {reader:18s} {before:.2%} → {after:.2%}, "
                  f"{100 * (after - before):+.2f} pp, "
                  f"{valid}/{block['assigned_occurrences']} matched readings, {terms} eligible terms")

    usage = data["deepseek_usage"]
    rates = usage["off_peak_microdollars_per_million_tokens"]
    print(f"DeepSeek usage on {usage['generated_chapters_each']} generated chapters per setup")
    for label, arm in usage["arms"].items():
        observed, no_cache = cost(arm, rates)
        print(f"  {label:12s} {arm['attempts']} attempts, {arm['inputs']:,} input tokens, "
              f"{arm['cache_read'] / arm['inputs']:.1%} cached, "
              f"${observed:.3f} with observed reuse, ${no_cache:.3f} repriced without cache")
    inputs = usage["arms"]["all_history"]["inputs"] / usage["arms"]["one_call"]["inputs"]
    print(f"  Full history used {inputs:.1f}× as many input tokens.")


if __name__ == "__main__":
    main()
