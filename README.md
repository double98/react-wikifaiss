AI Agent Comparison Experiment
==============================

This project compares three LLM-based agents on QA benchmarks:

- `BaselineAgent`: Direct answer from the model with no explicit reasoning.
- `CoTAgent`: Chain-of-thought style reasoning before answering.
- `ReActAgent`: Interleaves reasoning and tool use (e.g., Wikipedia search) to answer.

The main entry point (`main.py`) lets you run controlled experiments over sample data
or standard QA datasets, then analyze accuracy and behavior across agents.

Project Structure
-----------------

- `main.py`: Orchestrates model setup, agent creation, dataset loading, evaluation, and reporting.
- `agents.py`: Definitions of `BaselineAgent`, `CoTAgent`, and `ReActAgent`.
- `tools.py`: Tool definitions (e.g., Wikipedia search) used by the ReAct agent.
- `evaluation.py`: Dataset loaders, evaluator, and utilities for running experiments.
- `analyze_results.py`: Additional analysis utilities for saved results.
- `results_*.json` / `results_table_*.tex`: Example outputs from past runs.

Requirements
------------

- Python `>=3.12,<3.14`
- GPU(s) with sufficient VRAM for the chosen model
- The dependencies listed in `pyproject.toml`, including:
  - `transformers`, `accelerate`, `datasets`, `pandas`
  - `vllm` for fast generation
  - `wikipedia-api`, `sentencepiece`, `bitsandbytes`, `huggingface-hub`

Install dependencies (from the project root) with your preferred tool, for example:

```bash
pip install -e .
```

or, if you use `uv`:

```bash
uv sync
```

Running Experiments
-------------------

The default setup uses a local vLLM client via the `LocalLLM` class in `main.py`.
By default it loads `Qwen/Qwen2.5-7B-Instruct`; you can change this in the
`LocalLLM` constructor if needed.

Basic usage:

```bash
python main.py --dataset sample
```

Available datasets:

- `sample`: A small built-in dataset for quick sanity checks.
- `hotpot`: HotpotQA-style multi-hop QA.
- `fever`: FEVER fact-checking dataset.

To run on a dataset:

```bash
# Sample dataset (default 50 questions)
python main.py --dataset sample

# HotpotQA (expects local JSON file; see below)
python main.py --dataset hotpot --hotpot-file hotpotqa_dev.json --num-samples 200

# FEVER (expects local JSONL file)
python main.py --dataset fever --fever-file fever_dev.jsonl --num-samples 200
```

Downloading Datasets
--------------------

Helpers in `evaluation.py` can download HotpotQA and FEVER subsets for you.
Use the `--download` flag to fetch and save to a local file, then reuse that file
for subsequent runs:

```bash
# Download HotpotQA validation subset
python main.py --dataset hotpot --download --hotpot-file hotpotqa_dev.json --num-samples 200

# Download FEVER dev subset
python main.py --dataset fever --download --fever-file fever_dev.jsonl --num-samples 200
```

After downloading, run evaluations by omitting `--download` and pointing to the
saved file(s) with `--hotpot-file` / `--fever-file`.

Analyzing Results
-----------------

`Evaluator` (in `evaluation.py`) prints a summary and exports results to `results.json`.
You can perform further analysis with:

- `analyze_results.py` for post-hoc evaluation or visualization.
- Helper functions such as `compare_reasoning_quality` and `analyze_tool_usage`
  (see the bottom of `evaluation.py`).

Notes
-----

- This repo is intended as a reference for experimenting with different agent
  architectures (baseline, CoT, ReAct) under a common evaluation pipeline.
- You may need to adjust model names, GPU configuration, and dataset paths
  for your local environment.
  在此基础上增加了wiki18_100k向量检索功能
  采用wiki18_100w.jsonl和wiki18_100w_e5.index可以自行下载生成索引。
