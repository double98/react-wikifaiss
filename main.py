"""
Main script: Complete example of running the agent comparison experiment

This demonstrates how to:
1. Set up your model client (OpenAI, Anthropic, etc.)
2. Create all three agent types
3. Run evaluation
4. Analyze results
"""

import os
from agents import BaselineAgent, CoTAgent, ReActAgent
from tools import create_tools
from evaluation import (
    Evaluator,
    create_sample_dataset,
    load_hotpotqa_dataset,
    load_fever_dataset,
    download_hotpotqa,
    download_fever,
)
import sys
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
from vllm import LLM, SamplingParams

# =============================================================================
# STEP 1: Set up your LLM client
# =============================================================================


class LocalLLM:
    def __init__(self, model_name="/home/LLM/Qwen2.5-7B-Instruct"):
        print(f"Loading {model_name} with vLLM on GPUs...")
        
        # vLLM automatically parallelizes across all GPUs
        self.llm = LLM(
    model=model_name,
    tensor_parallel_size=4,
    dtype="auto",
    gpu_memory_utilization=0.7,  # was 0.9
    max_model_len=2048,
    enforce_eager=True,
)

        print("Model loaded and distributed across GPUs!")
    
    def generate(self, prompt, max_tokens=256, temperature=0.7, use_chat_format=True):
        """Generate with vLLM - much faster."""
        
        if use_chat_format:
            messages = [{"role": "user", "content": prompt}]
            # Simple chat format for Qwen
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        else:
            text = prompt
        
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.9
        )
        
        outputs = self.llm.generate([text], sampling_params)
        return outputs[0].outputs[0].text.strip()
    
    def generate_batch(self, prompts, max_tokens=256):
        """Process multiple prompts in parallel - very fast!"""
        sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=max_tokens
        )
        
        formatted = [f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n" for p in prompts]
        outputs = self.llm.generate(formatted, sampling_params)
        return [output.outputs[0].text.strip() for output in outputs]



# =============================================================================
# STEP 2: Initialize everything
# =============================================================================

def main():
    """Main experiment script"""
    parser = argparse.ArgumentParser(description="Run agent comparison experiment on datasets")
    parser.add_argument("--dataset", choices=["sample", "hotpot", "fever"], default="sample",
                        help="Dataset to run (sample, hotpot, fever)")
    parser.add_argument("--num-samples", type=int, default=0, help="Number of samples to load (0 for all)")
    parser.add_argument("--hotpot-file", type=str, default=None, help="Local HotpotQA JSON file path (optional)")
    parser.add_argument("--fever-file", type=str, default=None, help="Local FEVER JSON/JSONL file path (optional)")
    parser.add_argument("--download", action="store_true", help="Download the selected dataset to a local file and exit")
    args = parser.parse_args()

    print("="*80)
    print("AI AGENT COMPARISON EXPERIMENT")
    print("Comparing: Baseline vs Chain-of-Thought vs ReAct")
    print("="*80 + "\n")
    
    # Initialize model client
    print("Initializing model client...")
    

    # Allow explicit override via env var or future flags; for now we use mock to keep runs lightweight
    model_client = LocalLLM()

    print("✓ Model client initialized\n")
    
    # Create tools for ReAct
    print("Setting up tools...")
    tools = create_tools(use_real_wikipedia=True)  # Set to True for real Wikipedia
    print(f"✓ Tools created: {list(tools.keys())}\n")
    
    # Create agents
    print("Creating agents...")
    agents = {
        "baseline": BaselineAgent(model_client),
        "cot": CoTAgent(model_client),
        "react": ReActAgent(model_client, tools, max_steps=15)
    }
    print(f"✓ Agents created: {list(agents.keys())}\n")
    
    # Load dataset
    print("Loading dataset...")
    # If requested, download the selected dataset and exit
    if args.download:
        if args.dataset == "hotpot":
            out = args.hotpot_file or "/home/wanghy/code/ircot-main/raw_data/hotpotqa/hotpot_dev_distractor_v1.json"
            num = args.num_samples if args.num_samples > 0 else None
            ok = download_hotpotqa(out_path=out, split="validation", num_samples=num)
            if not ok:
                print("Download failed.")
                sys.exit(1)
            print("Download complete.")
            sys.exit(0)
        elif args.dataset == "fever":
            out = args.fever_file or "fever_dev.jsonl"
            num = args.num_samples if args.num_samples > 0 else None
            ok = download_fever(out_path=out, split="dev", num_samples=num)
            if not ok:
                print("Download failed.")
                sys.exit(1)
            print("Download complete.")
            sys.exit(0)
        else:
            print("Download only supported for 'hotpot' and 'fever' datasets.")
            sys.exit(1)
    if args.dataset == "sample":
        dataset = create_sample_dataset()
    elif args.dataset == "hotpot":
        num = args.num_samples if args.num_samples > 0 else None
        dataset = load_hotpotqa_dataset(args.hotpot_file or "/home/wanghy/code/ircot-main/raw_data/hotpotqa/hotpot_dev_distractor_v1.json", num_samples=num)
    elif args.dataset == "fever":
        num = args.num_samples if args.num_samples > 0 else None
        dataset = load_fever_dataset(split="dev", num_samples=num, filepath=args.fever_file)
    else:
        dataset = create_sample_dataset()

    print(f"✓ Dataset loaded: {len(dataset)} questions\n")
    
    # =============================================================================
    # STEP 3: Run evaluation
    # =============================================================================
    
    print("Starting evaluation...\n")
    evaluator = Evaluator(agents, dataset)
    results = evaluator.run_evaluation(verbose=True)
    
    # =============================================================================
    # STEP 4: Analyze results
    # =============================================================================
    
    # Print summary
    evaluator.print_summary()
    
    # Export results
    evaluator.export_results("results.json")
    
    # Analyze failures for each agent
    for agent_name in agents.keys():
        evaluator.analyze_failures(agent_name)
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)


# =============================================================================
# STEP 5: Additional analysis functions
# =============================================================================

def compare_reasoning_quality(results: dict):
    """Analyze the quality of reasoning across agents"""
    print("\n" + "="*80)
    print("REASONING QUALITY ANALYSIS")
    print("="*80 + "\n")
    
    for agent_name, agent_results in results.items():
        print(f"{agent_name.upper()}:")
        
        # Average reasoning steps per question
        avg_steps = sum(len(r.reasoning_steps) for r in agent_results) / len(agent_results)
        print(f"  Average reasoning steps: {avg_steps:.2f}")
        
        # Success rate by reasoning length
        short_reasoning = [r for r in agent_results if len(r.reasoning_steps) <= 3]
        long_reasoning = [r for r in agent_results if len(r.reasoning_steps) > 3]
        
        if short_reasoning:
            short_acc = sum(r.correct for r in short_reasoning) / len(short_reasoning)
            print(f"  Accuracy (≤3 steps): {short_acc:.2%}")
        
        if long_reasoning:
            long_acc = sum(r.correct for r in long_reasoning) / len(long_reasoning)
            print(f"  Accuracy (>3 steps): {long_acc:.2%}")
        
        print()


def analyze_tool_usage(results: dict):
    """Analyze tool usage patterns for ReAct agent"""
    print("\n" + "="*80)
    print("TOOL USAGE ANALYSIS (ReAct only)")
    print("="*80 + "\n")
    
    if "react" in results:
        react_results = results["react"]
        
        # Questions by tool usage
        no_tools = [r for r in react_results if r.tool_calls == 0]
        few_tools = [r for r in react_results if 1 <= r.tool_calls <= 2]
        many_tools = [r for r in react_results if r.tool_calls > 2]
        
        print(f"No tools used: {len(no_tools)} questions")
        if no_tools:
            print(f"  Accuracy: {sum(r.correct for r in no_tools) / len(no_tools):.2%}")
        
        print(f"1-2 tools used: {len(few_tools)} questions")
        if few_tools:
            print(f"  Accuracy: {sum(r.correct for r in few_tools) / len(few_tools):.2%}")
        
        print(f"3+ tools used: {len(many_tools)} questions")
        if many_tools:
            print(f"  Accuracy: {sum(r.correct for r in many_tools) / len(many_tools):.2%}")


if __name__ == "__main__":
    main()