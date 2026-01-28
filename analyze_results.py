#!/usr/bin/env python3
"""
Analyze evaluation results and extract ReAct failure cases.

Usage:
  python analyze_results.py --file results_hotpot.json --agent react --top 10

Works with common results.json structures produced by the evaluation harness.
"""

import argparse
import json
import csv
from pathlib import Path


def load_results(path):
    data = json.loads(Path(path).read_text())
    # Normalize to a list of samples
    if isinstance(data, dict):
        # common keys: 'samples', 'results', or top-level list stored as dict
        for k in ("samples", "results", "data"):
            if k in data and isinstance(data[k], list):
                return data[k]
        # maybe the dict itself is a single sample
        return [data]
    if isinstance(data, list):
        return data
    raise RuntimeError("Unsupported results format")


def extract_agent_info(sample, agent_name):
    """Try several heuristics to get the agent trace and final answer."""
    # 1) sample might have per-agent dict
    if agent_name in sample:
        agent = sample[agent_name]
        return agent

    # 2) sample may have 'agents' or 'predictions'
    for key in ("agents", "predictions", "outputs"):
        if key in sample and isinstance(sample[key], dict) and agent_name in sample[key]:
            return sample[key][agent_name]

    # 3) find candidate keys that contain agent_name
    for k, v in sample.items():
        if agent_name in k.lower():
            return v

    # 4) fallback: return None
    return None


def is_incorrect(agent_info, sample):
    # Heuristics: look for 'correct', 'is_correct', 'accuracy', or compare 'answer' vs 'gold'
    if not agent_info:
        return True
    if isinstance(agent_info, dict):
        if agent_info.get("is_correct") is False:
            return True
        if agent_info.get("correct") is False:
            return True
        if "answer" in agent_info and "gold" in sample:
            return str(agent_info.get("answer") or "").strip() != str(sample.get("gold") or sample.get("label") or "").strip()
    return False


def format_trace(agent_info):
    if not agent_info:
        return "(no trace)"
    if isinstance(agent_info, str):
        return agent_info
    # agent_info may contain 'trace', 'log', 'thoughts', 'steps'
    for k in ("trace", "log", "thoughts", "steps", "reasoning"):
        if k in agent_info:
            return json.dumps(agent_info[k], ensure_ascii=False, indent=2)
    # fallback to entire dict
    return json.dumps(agent_info, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True, help="Path to results json")
    p.add_argument("--agent", default="react",
                   help="Agent name to analyze (react/cot/baseline)")
    p.add_argument("--top", type=int, default=20,
                   help="Number of failure cases to print/save")
    p.add_argument("--out-csv", default=None,
                   help="Optional CSV path to save failures")
    args = p.parse_args()

    samples = load_results(args.file)
    failures = []

    for i, s in enumerate(samples):
        agent_info = extract_agent_info(s, args.agent)
        if is_incorrect(agent_info, s):
            q = s.get("question") or s.get("query") or s.get(
                "input") or s.get("prompt") or s.get("claim") or ""
            gold = s.get("gold") or s.get("label") or s.get(
                "answer") or s.get("target")
            final = None
            if isinstance(agent_info, dict):
                final = agent_info.get("answer") or agent_info.get(
                    "final_answer") or agent_info.get("output")
            elif isinstance(agent_info, str):
                final = agent_info
            failures.append({
                "idx": i,
                "question": q,
                "gold": gold,
                "pred": final,
                "agent_info": agent_info,
            })

    print(f"Loaded {len(samples)} samples from {args.file}")
    print(f"Found {len(failures)} failures for agent '{args.agent}'")

    # Print top-k failures with traces
    for f in failures[: args.top]:
        print("\n" + "-" * 80)
        print(f"Sample #{f['idx']}")
        print(f"Question: {f['question']}")
        print(f"Gold: {f['gold']}")
        print(f"Pred: {f['pred']}")
        print("Trace:")
        print(format_trace(f["agent_info"]))

    if args.out_csv and failures:
        keys = ["idx", "question", "gold", "pred"]
        with open(args.out_csv, "w", newline="", encoding="utf8") as fh:
            writer = csv.DictWriter(fh, keys)
            writer.writeheader()
            for f in failures:
                writer.writerow({k: (f.get(k) or "") for k in keys})
        print(f"Saved {len(failures)} failures to {args.out_csv}")


if __name__ == "__main__":
    main()
