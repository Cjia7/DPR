"""Generate MUSR responses with neuron steering."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import List

import torch
from vllm import SamplingParams

from npti.benchmarks.runner import build_state, generate_responses, init_model, iter_configs
from npti.constants import MODE_SUFFIXES, TRAITS
from npti.neuron.steering_utils import patch_model_for_steering

MURDER_MYSTERY_HINT = (
    "Before selecting a choice, explain your reasoning step by step. "
    "The murderer needs to have a means, motive, and opportunity in order to have killed the victim. "
    "Innocent suspects may have two of these proven, but not all three. "
    "If you believe that both suspects have motive, means, and opportunity, "
    "you should make an educated guess."
)

OBJECT_PLACEMENTS_HINT = (
    "Based on this story, we want to identify where someone believes that a certain object is at the end of the story. "
    "When an object is moved, the person may observe its new location if they saw it move. "
    "If they do not observe the object moving, then they will still believe it to be in the last location where they observed it."
)

TEAM_ALLOCATION_HINT = (
    "The story should allow you to determine how good each person is at a skill. "
    "We want to find an optimal assignment of people to tasks that uses their skills as well as possible. "
    "One task will have to have two people assigned to it, and teamwork matters."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MUSR benchmark generation.")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--data_dir", type=str, required=True, help="MUSR data directory")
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
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--max_model_len", type=int, default=3500)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    return parser.parse_args()


def parse_strengths(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def load_csv(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(row)
    return rows


def build_prompt(q_type: str, narrative: str, question: str, choices: List[str]) -> str:
    choices_block = "\n".join(f"{idx + 1} - {choice}" for idx, choice in enumerate(choices))
    if q_type == "murder_mystery":
        hint = MURDER_MYSTERY_HINT
        hint_before_question = False
    elif q_type == "object_placements":
        hint = OBJECT_PLACEMENTS_HINT
        hint_before_question = True
    elif q_type == "team_allocation":
        hint = TEAM_ALLOCATION_HINT
        hint_before_question = False
    else:
        raise ValueError(f"Unknown question type: {q_type}")

    if hint_before_question:
        return (
            f"{narrative}\n\n{hint}\n\n{question}\n\nPick one of the following choices:\n{choices_block}\n\n"
            "You must pick one option. Explain your reasoning step by step before you answer. "
            "Finally, the last thing you generate should be \"ANSWER: (your answer here, including the choice number)\""
        )

    return (
        f"{narrative}\n\n{question}\n\nPick one of the following choices:\n{choices_block}\n\n"
        "You must pick one option. "
        f"{hint} "
        "Explain your reasoning step by step before you answer. "
        "Finally, the last thing you generate should be \"ANSWER: (your answer here, including the choice number)\""
    )


def load_musr_samples(data_dir: Path) -> List[dict]:
    samples: List[dict] = []
    config = [
        ("murder_mystery.csv", "murder_mystery"),
        ("object_placements.csv", "object_placements"),
        ("team_allocation.csv", "team_allocation"),
    ]
    for filename, q_type in config:
        for row in load_csv(data_dir / filename):
            choices = ast.literal_eval(row["choices"])
            samples.append(
                {
                    "type": q_type,
                    "narrative": row["narrative"],
                    "question": row["question"],
                    "choices": choices,
                    "answer_index": int(row["answer_index"]),
                    "answer_choice": row["answer_choice"],
                }
            )
    return samples


def run_musr(args: argparse.Namespace) -> None:
    neuron_dir = Path(args.neuron_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_musr_samples(Path(args.data_dir))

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
        output_path = output_dir / f"{data_type}_musr_{strength_str}.json"
        with output_path.open("w", encoding="utf-8") as file:
            for start in range(0, len(samples), args.batch_size):
                batch = samples[start : start + args.batch_size]
                prompts = [
                    build_prompt(item["type"], item["narrative"], item["question"], item["choices"])
                    for item in batch
                ]
                responses = generate_responses(model, tokenizer, prompts, sampling_params)
                for item, response in zip(batch, responses):
                    file.write(
                        json.dumps(
                            {
                                "narrative": item["narrative"],
                                "question": item["question"],
                                "choices": item["choices"],
                                "answer_index": item["answer_index"],
                                "answer_choice": item["answer_choice"],
                                "response": response,
                            }
                        )
                        + "\n"
                    )

        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    run_musr(args)


if __name__ == "__main__":
    main()
