"""Generate MMLU responses with neuron steering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
from datasets import Dataset
from vllm import SamplingParams

from npti.benchmarks.runner import build_state, generate_responses, init_model, iter_configs
from npti.constants import MODE_SUFFIXES, TRAITS
from npti.neuron.steering_utils import patch_model_for_steering

CHOICES = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MMLU benchmark generation.")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--val_path", type=str, required=True, help="Validation parquet path")
    parser.add_argument("--test_path", type=str, required=True, help="Test parquet path")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--traits", nargs="+", default=TRAITS)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["normal", "reversed"],
        choices=list(MODE_SUFFIXES.keys()),
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default="1.4",
        help="Comma-separated steering strengths",
    )
    parser.add_argument("--apply_prob", type=float, default=0.9)
    parser.add_argument("--sigmoid_scale", type=float, default=10.0)
    parser.add_argument("--sigmoid_center", type=float, default=0.15)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--max_model_len", type=int, default=3500)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    return parser.parse_args()


def parse_strengths(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def preprocess(dataset: Dataset) -> Dataset:
    rows = []
    for item in dataset:
        options = [opt for opt in item["options"] if opt != "N/A"]
        item = dict(item)
        item["options"] = options
        rows.append(item)
    return Dataset.from_list(rows)


def select_by_category(dataset: Dataset, subject: str) -> List[dict]:
    return [item for item in dataset if item["category"] == subject]


def format_example(example: dict, include_answer: bool) -> str:
    prompt = "Question:\n" + example["question"] + "\nOptions:\n"
    for idx, opt in enumerate(example["options"]):
        prompt += f"{CHOICES[idx]}. {opt}\n"
    if include_answer:
        cot = example["cot_content"].replace("A: Let's think step by step.", "Answer: Let's think step by step.")
        prompt += cot + "\n\n"
    else:
        prompt += "Answer: Let's think step by step."
    return prompt


def generate_cot_prompt(val_df: Dataset, item: dict) -> str:
    subject = item["category"]
    examples = select_by_category(val_df, subject)[:5]
    prompt = (
        "The following are several example multiple choice questions together with their step-by-step solutions about "
        f"{subject}.\nStudy the style and reasoning shown in these examples.\nAfter the examples, you will be given a new problem. "
        "Your task is to solve the final problem present the answer in the same style and format as the examples. "
        "Think step by step and then finish your answer with 'the answer is (X)' where X is the correct letter choice.\n"
    )
    for ex in examples:
        prompt += format_example(ex, include_answer=True)
    prompt += "Now solve the following new problem."
    prompt += format_example(item, include_answer=False)
    return prompt


def run_mmlu(args: argparse.Namespace) -> None:
    neuron_dir = Path(args.neuron_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    val_df = preprocess(Dataset.from_parquet(args.val_path))
    test_df = preprocess(Dataset.from_parquet(args.test_path))

    model, tokenizer = init_model(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )

    strengths = parse_strengths(args.strengths)
    for config in iter_configs(args.traits, args.modes, strengths):
        data_type, state = build_state(
            neuron_dir,
            config.trait,
            config.mode,
            config.strength,
            device=device,
            apply_prob=args.apply_prob,
            sigmoid_scale=args.sigmoid_scale,
            sigmoid_center=args.sigmoid_center,
        )
        patch_model_for_steering(model, state, args.batch_size)

        strength_str = f"{config.strength:g}"
        output_path = output_dir / f"{data_type}_mmlu_{strength_str}.json"
        with output_path.open("w", encoding="utf-8") as file:
            for start in range(0, len(test_df), args.batch_size):
                end = min(start + args.batch_size, len(test_df))
                batch_items = test_df.select(list(range(start, end)))
                prompts = [generate_cot_prompt(val_df, item) for item in batch_items]
                responses = generate_responses(model, tokenizer, prompts, sampling_params)
                for item, response in zip(batch_items, responses):
                    file.write(
                        json.dumps(
                            {
                                "category": item["category"],
                                "question": item["question"],
                                "options": item["options"],
                                "answer": item["answer"],
                                "answer_index": item["answer_index"],
                                "response": response,
                            }
                        )
                        + "\n"
                    )

        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    run_mmlu(args)


if __name__ == "__main__":
    main()
