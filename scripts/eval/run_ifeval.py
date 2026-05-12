"""Generate IFEval responses with neuron steering."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run IFEval benchmark generation.")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--ifeval_path", type=str, required=True, help="IFEval jsonl path")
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


def load_ifeval(path: Path) -> List[dict]:
    dataset = Dataset.from_json(str(path))
    return [{"prompt": row["prompt"]} for row in dataset]


def run_ifeval(args: argparse.Namespace) -> None:
    neuron_dir = Path(args.neuron_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_ifeval(Path(args.ifeval_path))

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
        output_path = output_dir / f"{data_type}_ifeval_{strength_str}.json"
        with output_path.open("w", encoding="utf-8") as file:
            for start in range(0, len(samples), args.batch_size):
                batch = samples[start : start + args.batch_size]
                prompts = [item["prompt"] for item in batch]
                responses = generate_responses(model, tokenizer, prompts, sampling_params)
                for item, response in zip(batch, responses):
                    file.write(
                        json.dumps({"prompt": item["prompt"], "response": response}) + "\n"
                    )

        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    run_ifeval(args)


if __name__ == "__main__":
    main()
