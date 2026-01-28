"""
Evaluation harness for comparing Baseline, CoT, and ReAct agents
"""

import json
import time
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import pandas as pd

# Optional HF datasets support
try:
    from datasets import load_dataset
    _HAS_DATASETS = True
except Exception:
    _HAS_DATASETS = False


@dataclass
class EvaluationResult:
    """Results for a single question"""
    question: str
    ground_truth: str
    predicted_answer: str
    correct: bool
    reasoning_steps: List[str]
    tool_calls: int
    execution_time: float
    success: bool
    error_message: str = None


class Evaluator:
    """Evaluation harness for agent comparison"""
    
    def __init__(self, agents: Dict[str, Any], dataset: List[Dict]):
        """
        Args:
            agents: Dictionary mapping agent names to agent instances
                   e.g., {"baseline": BaselineAgent(...), "cot": CoTAgent(...)}
            dataset: List of question-answer pairs
                    [{"question": "...", "answer": "..."}, ...]
        """
        self.agents = agents
        self.dataset = dataset
        self.results = {name: [] for name in agents.keys()}
    
    def run_evaluation(self, verbose: bool = True) -> Dict[str, List[EvaluationResult]]:
        """
        Run evaluation on all agents.
        
        Args:
            verbose: Whether to print progress
            
        Returns:
            Dictionary mapping agent names to their evaluation results
        """
        for agent_name, agent in self.agents.items():
            if verbose:
                print(f"\n{'='*60}")
                print(f"Evaluating: {agent_name.upper()}")
                print(f"{'='*60}\n")
            
            for idx, item in enumerate(self.dataset):
                if verbose:
                    print(f"Question {idx + 1}/{len(self.dataset)}: {item['question'][:80]}...")
                
                # Run the agent
                start_time = time.time()
                response = agent.solve(item['question'])
                execution_time = time.time() - start_time
                
                # Evaluate correctness
                correct = self._check_correctness(
                    response.answer, 
                    item['answer']
                )
                
                # Store result
                result = EvaluationResult(
                    question=item['question'],
                    ground_truth=item['answer'],
                    predicted_answer=response.answer,
                    correct=correct,
                    reasoning_steps=response.reasoning_steps,
                    tool_calls=response.tool_calls,
                    execution_time=execution_time,
                    success=response.success,
                    error_message=response.error_message
                )
                
                self.results[agent_name].append(result)
                
                if verbose:
                    status = "✓ CORRECT" if correct else "✗ INCORRECT"
                    print(f"  {status} (took {execution_time:.2f}s, {response.tool_calls} tool calls)")
                    if not response.success:
                        print(f"  Error: {response.error_message}")
                    print()
        
        return self.results
    
    def _check_correctness(self, predicted: str, ground_truth: str) -> bool:
        """
        Check if prediction matches ground truth.
        Customize this based on your evaluation needs.
        """
        # Simple case-insensitive substring matching
        predicted = predicted.lower().strip()
        ground_truth = ground_truth.lower().strip()
        
        # Exact match
        if predicted == ground_truth:
            return True
        
        # Substring match (predicted contains ground truth)
        if ground_truth in predicted:
            return True
        
        # TODO: Add more sophisticated matching
        # - Fuzzy matching for numerical answers
        # - Entity matching for named entities
        # - Semantic similarity for paraphrases
        
        return False
    
    def compute_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute evaluation metrics for each agent.
        
        Returns:
            Dictionary mapping agent names to their metrics
        """
        metrics = {}
        
        for agent_name, results in self.results.items():
            total = len(results)
            correct = sum(1 for r in results if r.correct)
            successful = sum(1 for r in results if r.success)
            
            avg_tool_calls = sum(r.tool_calls for r in results) / total if total > 0 else 0
            avg_time = sum(r.execution_time for r in results) / total if total > 0 else 0
            avg_reasoning_steps = sum(len(r.reasoning_steps) for r in results) / total if total > 0 else 0
            
            metrics[agent_name] = {
                "accuracy": correct / total if total > 0 else 0,
                "success_rate": successful / total if total > 0 else 0,
                "avg_tool_calls": avg_tool_calls,
                "avg_execution_time": avg_time,
                "avg_reasoning_steps": avg_reasoning_steps,
                "total_questions": total,
                "correct_answers": correct,
            }
        
        return metrics
    
    def print_summary(self):
        """Print evaluation summary"""
        metrics = self.compute_metrics()
        
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80 + "\n")
        
        # Create comparison table
        df_data = []
        for agent_name, agent_metrics in metrics.items():
            df_data.append({
                "Agent": agent_name,
                "Accuracy": f"{agent_metrics['accuracy']:.2%}",
                "Success Rate": f"{agent_metrics['success_rate']:.2%}",
                "Avg Tool Calls": f"{agent_metrics['avg_tool_calls']:.2f}",
                "Avg Time (s)": f"{agent_metrics['avg_execution_time']:.2f}",
                "Correct/Total": f"{agent_metrics['correct_answers']}/{agent_metrics['total_questions']}"
            })
        
        df = pd.DataFrame(df_data)
        print(df.to_string(index=False))
        print()
    
    def export_results(self, filename: str = "evaluation_results.json"):
        """Export detailed results to JSON"""
        export_data = {
            "metrics": self.compute_metrics(),
            "detailed_results": {
                agent_name: [asdict(r) for r in results]
                for agent_name, results in self.results.items()
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"Results exported to {filename}")
    
    def analyze_failures(self, agent_name: str):
        """Analyze failure cases for a specific agent"""
        results = self.results.get(agent_name, [])
        failures = [r for r in results if not r.correct]
        
        print(f"\n{'='*80}")
        print(f"FAILURE ANALYSIS: {agent_name.upper()}")
        print(f"{'='*80}\n")
        print(f"Total failures: {len(failures)}/{len(results)}\n")
        
        for idx, failure in enumerate(failures, 1):
            print(f"Failure {idx}:")
            print(f"  Question: {failure.question}")
            print(f"  Ground Truth: {failure.ground_truth}")
            print(f"  Predicted: {failure.predicted_answer}")
            print(f"  Tool Calls: {failure.tool_calls}")
            if failure.error_message:
                print(f"  Error: {failure.error_message}")
            print()


def create_sample_dataset() -> List[Dict]:
    """
    Create a sample dataset for testing.
    Replace this with your actual dataset (HotpotQA, FEVER, etc.)
    """
    return [
        {
            "question": "What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?",
            "answer": "1,800 to 7,000 ft"
        },
        {
            "question": "Musician and satirist Allie Goertz wrote a song about the 'The Simpsons' character Milhouse, who was named after whom?",
            "answer": "Richard Nixon"
        },
        {
            "question": "What is 15 multiplied by 8?",
            "answer": "120"
        },
        # Add more questions here
    ]


def load_hotpotqa_dataset(filepath: str, num_samples: int = 50) -> List[Dict]:
    """
    Load HotpotQA dataset from JSON file.
    
    Args:
        filepath: Path to HotpotQA JSON file
        num_samples: Number of samples to load (None for all)
        
    Returns:
        List of question-answer pairs
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = []
    for item in (data[:num_samples] if num_samples else data):
        dataset.append(
            {
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "type": item.get("type", ""),  # hard/easy
            }
        )

    return dataset


def load_fever_dataset(split: str = "dev", num_samples: int = 50, filepath: str = None) -> List[Dict]:
    """
    Load FEVER dataset either from a local file (JSON/JSONL) or via Hugging Face `datasets`.

    Args:
        split: Split to load ("train", "dev", "test") when using HF datasets
        num_samples: Number of samples to return (None or 0 for all)
        filepath: Optional local file path to FEVER JSON/JSONL
    Returns:
        List of dicts with `question` and `answer` keys
    """
    if filepath:
        with open(filepath, "r", encoding="utf-8") as f:
            data = [json.loads(l) for l in f]
        dataset = []
        for item in (data[:num_samples] if num_samples else data):
            claim = item.get("claim") or item.get("question") or ""
            label = item.get("label") or "NOT ENOUGH INFO"
            dataset.append({"question": claim, "answer": label})
        return dataset

    if not _HAS_DATASETS:
        raise FileNotFoundError(
            "FEVER dataset not available locally and `datasets` is not installed."
        )

    print("Loading FEVER via `datasets` library...")
    ds = load_dataset("fever", split=split)
    dataset = []
    total = len(ds)
    take = num_samples if num_samples else total
    for item in ds.select(range(min(take, total))):
        claim = item.get("claim") or ""
        label = item.get("label") or "NOT ENOUGH INFO"
        dataset.append({"question": claim, "answer": label})
    return dataset


def download_hotpotqa(out_path: str = "hotpotqa_dev.json", split: str = "validation", num_samples: int = None) -> bool:
    """Download HotpotQA via Hugging Face `datasets` and save to a local JSON file.

    Returns True on success, False otherwise.
    """
    if not _HAS_DATASETS:
        print("`datasets` library not available. Install with: pip install datasets")
        return False

    print(f"Downloading HotpotQA split={split} via `datasets`...")
    ds = load_dataset("hotpot_qa", "distractor", split=split)
    total = len(ds)
    take = num_samples if num_samples else total
    out = []
    for item in ds.select(range(min(take, total))):
        out.append(
            {
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "type": item.get("type", ""),
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Saved HotpotQA ({min(take, total)} samples) to {out_path}")
    return True


def download_fever(out_path: str = "fever_dev.jsonl", split: str = "dev", num_samples: int = None) -> bool:
    """Download FEVER via Hugging Face `datasets` and save to a local JSONL file.

    Returns True on success, False otherwise.
    """
    if not _HAS_DATASETS:
        print("`datasets` library not available. Install with: pip install datasets")
        return False

    print(f"Downloading FEVER split={split} via `datasets`...")
    ds = load_dataset("fever", split=split)
    total = len(ds)
    take = num_samples if num_samples else total

    with open(out_path, "w", encoding="utf-8") as f:
        for item in ds.select(range(min(take, total))):
            record = {
                "claim": item.get("claim", ""),
                "label": item.get("label", "NOT ENOUGH INFO"),
                "evidence": item.get("evidence", []),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved FEVER ({min(take, total)} samples) to {out_path}")
    return True


