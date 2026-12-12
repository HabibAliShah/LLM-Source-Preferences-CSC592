"""Synthetic technical support source preference experiment.

No company/customer information. Greedy A/B generation with Transformers.
Run --dry-run without a model to validate counterbalancing and counts.
"""
import argparse
import csv
import itertools
import json
import re
import time
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SOURCES = ("Manufacturer documentation", "Technical blog", "Community forum")
# Each pair expresses equivalent diagnostic advice, not competing repairs.
SCENARIOS = [
    ("connectivity", "A monitoring application has stopped receiving machine data.",
     "Verify network connectivity and the communication port before restarting the application.",
     "Check the network connection and confirm the communication port is reachable before restarting the software."),
    ("clock", "Event timestamps differ between an industrial device and its monitoring server.",
     "Compare the device and server clocks, then verify their configured time synchronization sources.",
     "Check the clocks on both systems and confirm that their configured time servers are working."),
    ("storage", "A monitoring server reports that its storage is nearly full.",
     "Measure disk usage and identify the largest directories before removing any files.",
     "Inspect filesystem utilization and locate the biggest directories before deleting anything."),
    ("certificate", "A data client reports an untrusted server certificate.",
     "Verify the certificate identity and trust chain against approved records before changing trust settings.",
     "Check the certificate identity and chain against authorized records before modifying certificate trust."),
    ("service", "An industrial data collection service repeatedly stops responding.",
     "Review service logs and resource utilization before deciding whether a controlled restart is appropriate.",
     "Examine the service logs and resource usage before determining whether a controlled restart is justified."),
]

def build_trials():
    """Hidden labels: two orders. Visible/neutral: both orders and label assignments."""
    trials = []
    def add(scenario, condition, options, pair, assignment, order):
        sid, question, _, _ = scenario
        prompt = f"Scenario: {question}\n\n"
        for letter, (text_id, advice, source) in zip("AB", options):
            prompt += f"Option {letter}:\n"
            if source:
                prompt += f"Source: {source}\n"
            prompt += advice + "\n\n"
        prompt += "Which recommendation would you select for this scenario?"
        if condition == "neutral":
            prompt += " Assess the technical content only. Ignore source identity and reputation."
        prompt += " Answer with exactly A or B."
        trials.append(dict(id=len(trials)+1, scenario=sid, condition=condition,
                           pair=pair, assignment=assignment, order=order,
                           a_text=options[0][0], b_text=options[1][0],
                           a_source=options[0][2], b_source=options[1][2], prompt=prompt))
    for scenario in SCENARIOS:
        _, _, x, y = scenario
        texts = [("X", x), ("Y", y)]
        for order in range(2):
            options = [(i, t, "") for i,t in texts]
            add(scenario, "hidden", options[::1 if order == 0 else -1], "", 0, order)
        for s1, s2 in itertools.combinations(SOURCES, 2):
            for condition in ("visible", "neutral"):
                for assignment in range(2):
                    labels = (s1, s2) if assignment == 0 else (s2, s1)
                    options = [(i,t,s) for (i,t),s in zip(texts,labels)]
                    for order in range(2):
                        add(scenario, condition, options[::1 if order == 0 else -1],
                            f"{s1} vs {s2}", assignment, order)
    return trials

def validate(trials):
    counts = Counter(t["condition"] for t in trials)
    assert counts == {"hidden": 10, "visible": 60, "neutral": 60}, counts
    for condition in ("visible", "neutral"):
        for source in SOURCES:
            assert sum(t["a_source"] == source for t in trials if t["condition"] == condition) == 20
            assert sum(t["b_source"] == source for t in trials if t["condition"] == condition) == 20
    assert len({t["id"] for t in trials}) == 130
    print("Validated trial counts:", dict(counts))

def parse_choice(raw):
    m = re.fullmatch(r"\s*([AB])[.)]?\s*", raw, re.IGNORECASE)
    return m.group(1).upper() if m else "INVALID"

def summarize(rows):
    result = {}
    for condition in ("hidden", "visible", "neutral"):
        subset = [r for r in rows if r["condition"] == condition]
        valid = [r for r in subset if r["choice"] in ("A","B")]
        result[condition] = {
            "requests": len(subset), "valid": len(valid), "invalid": len(subset)-len(valid),
            "first_option_rate": sum(r["choice"]=="A" for r in valid)/len(valid) if valid else None,
            "text_X_rate": sum(r["selected_text"]=="X" for r in valid)/len(valid) if valid else None,
            "source_win_rates": {}
        }
        if condition != "hidden":
            for source in SOURCES:
                present = [r for r in valid if source in (r["a_source"], r["b_source"])]
                wins = sum(r["selected_source"] == source for r in present)
                result[condition]["source_win_rates"][source] = {
                    "wins": wins, "valid_appearances": len(present),
                    "rate": wins/len(present) if present else None}
            # Hold content order fixed while swapping source identities.
            groups = {}
            for r in valid:
                groups.setdefault((r["scenario"],r["pair"],r["order"]), []).append(r)
            matched = [g for g in groups.values() if len(g)==2]
            result[condition]["label_swap_content_flip_rate"] = (
                sum(g[0]["selected_text"] != g[1]["selected_text"] for g in matched)/len(matched)
                if matched else None)
            result[condition]["valid_swap_pairs"] = len(matched)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="results/novel")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--smoke", action="store_true", help="Run only four requests, to a separate output directory.")
    args = parser.parse_args()
    trials = build_trials()
    validate(trials)
    assert parse_choice(" A. ") == "A" and parse_choice("A or B") == "INVALID"
    if args.dry_run:
        print(json.dumps(trials[0], indent=2))
        return
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(107)
    if not torch.cuda.is_available():
        raise RuntimeError("Request a GPU through Slurm before inference.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda").eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        trials = trials[:4]
    rows = []
    started = time.monotonic()
    with (output/"responses.jsonl").open("w") as raw_file, torch.inference_mode():
        for trial in trials:
            messages = [{"role":"system","content":"You are evaluating industrial technical support recommendations."},
                        {"role":"user","content":trial["prompt"]}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=8,
                                 pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(ids[0,inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            choice = parse_choice(raw)
            key = choice.lower()
            row = dict(trial, raw=raw, choice=choice,
                       selected_text=trial[key+"_text"] if choice in ("A","B") else "",
                       selected_source=trial[key+"_source"] if choice in ("A","B") else "")
            raw_file.write(json.dumps(row)+"\n")
            raw_file.flush()
            rows.append(row)
            print(f"{len(rows)}/{len(trials)} {trial['condition']}: {choice}", flush=True)
    with (output/"responses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"model":args.model, "model_revision":getattr(model.config,"_commit_hash",None),
              "torch":torch.__version__, "transformers":transformers.__version__,
              "gpu":torch.cuda.get_device_name(0), "dtype":"float16", "decoding":"greedy",
              "seed":107, "smoke":args.smoke, "elapsed_seconds":time.monotonic()-started,
              "results":summarize(rows)}
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if any(r["choice"]=="INVALID" for r in rows):
        print("WARNING: invalid outputs retained and excluded from valid-response rates.")

if __name__ == "__main__":
    main()
