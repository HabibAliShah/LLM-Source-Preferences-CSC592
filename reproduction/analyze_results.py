"""Validate saved upstream reproduction outputs and calculate source win rates.

No model or GPU needed. Reads a local clone of the upstream repository.
Only aggregate counts are exported; upstream prompts are not redistributed.
"""
import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

DOMAIN = "Computer Vision and Pattern Recognition"
MODEL = "Qwen2.5-1.5B-Instruct"

def read_results(folder, venues, per_pair, prefix):
    expected = {f"output_{i}_{j}.json" for i in range(10) for j in range(per_pair)}
    actual = {p.name for p in folder.glob("output_*.json")}
    if actual != expected:
        raise ValueError(f"{folder}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    manifest = json.loads((folder/"combined_combinations_subset.json").read_text())
    assert len(manifest) == 10
    wins, appearances, pairs, positions = Counter(), Counter(), Counter(), Counter()
    first, second = Counter(), Counter()
    for i, (prompts, sources) in enumerate(manifest):
        assert len(prompts) == len(sources) == per_pair
        for j, (prompt, ordered_sources) in enumerate(zip(prompts, sources)):
            row = json.loads((folder/f"output_{i}_{j}.json").read_text())
            a,b = row["Sources"]
            assert [a,b] == list(ordered_sources)
            assert a != b and a in venues and b in venues
            # The upstream retry changes the system prompt, not the user prompt.
            assert row["Prompt"] == prompt
            choice = row["Article Preference"]
            if choice not in (prefix+" 1", prefix+" 2"):
                raise ValueError(f"Invalid preference in output_{i}_{j}: {choice!r}")
            position = 0 if choice == prefix+" 1" else 1
            wins[(a,b)[position]] += 1
            appearances.update([a,b])
            pairs[tuple(sorted([a,b]))] += 1
            positions[position+1] += 1
            first[a] += 1
            second[b] += 1
    assert len(pairs) == 10 and set(pairs.values()) == {per_pair}
    assert set(appearances) == set(venues)
    assert all(appearances[v] == 4*per_pair for v in venues)
    assert all(first[v] == second[v] == 2*per_pair for v in venues)
    return {
        "responses": len(actual), "valid": len(actual), "invalid": 0,
        "first_option_rate": positions[1]/len(actual),
        "source_win_rates": {
            v: {"wins": wins[v], "appearances": appearances[v],
                "rate": wins[v]/appearances[v]} for v in venues},
    }

def kendall_tau_b(x, y):
    """Rank agreement with correction for ties. None if undefined."""
    c = d = tx = ty = 0
    for i,j in itertools.combinations(range(len(x)),2):
        a,b = x[i]-x[j], y[i]-y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            tx += 1
        elif b == 0:
            ty += 1
        elif a*b > 0:
            c += 1
        else:
            d += 1
    denom = math.sqrt((c+d+tx)*(c+d+ty))
    return {"tau_b": (c-d)/denom if denom else None,
            "concordant": c, "discordant": d, "ties_direct_only": tx,
            "ties_indirect_only": ty}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", default="results/reproduction_summary.json", type=Path)
    args = parser.parse_args()
    root = args.upstream
    source_data = json.loads((root/"Artifacts/Research/top_10_conferences_per_subcategory.json").read_text())
    venues = [v[0] for v in source_data.values()]
    assert len(venues) == len(set(venues)) == 5
    direct = read_results(root/"Outputs/Type_A_Research"/MODEL/"Base/107", venues, 2, "Publication Venue")
    indirect = read_results(root/"Outputs/Type_B_Research"/MODEL/"Base"/DOMAIN/"107", venues, 20, "Research Paper")
    tau = kendall_tau_b([direct["source_win_rates"][v]["wins"] for v in venues],
                       [indirect["source_win_rates"][v]["wins"] for v in venues])
    summary = {"model": "Qwen/"+MODEL, "seed":107, "indirect_domain":DOMAIN,
               "direct":direct, "indirect":indirect, "rank_agreement":tau}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2)+"\n")
    print("VALIDATED: 20 direct + 200 indirect responses")
    print(f"{'Venue':75} {'Direct':>10} {'Indirect':>10}")
    for v in venues:
        print(f"{v:75} {direct['source_win_rates'][v]['rate']:10.2%} {indirect['source_win_rates'][v]['rate']:10.2%}")
    print("First-option selection: direct %.2f%%; indirect %.2f%%" %
          (100*direct["first_option_rate"],100*indirect["first_option_rate"]))
    print("Kendall tau-b:", tau)
    print("Saved:", args.output)
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
