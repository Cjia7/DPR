"""Generate BBH responses with neuron steering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from vllm import SamplingParams

from npti.benchmarks.runner import build_state, generate_responses, init_model, iter_configs
from npti.constants import MODE_SUFFIXES, TRAITS
from npti.neuron.steering_utils import patch_model_for_steering


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BBH benchmark generation.")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--bbh_dir", type=str, required=True, help="BBH data directory")
    parser.add_argument("--cot_dir", type=str, required=True, help="CoT prompt directory")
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


def load_bbh_examples(bbh_dir: Path) -> List[dict]:
    examples: List[dict] = []
    for path in sorted(bbh_dir.glob("*.json")):
        task_name = path.stem
        data = json.loads(path.read_text(encoding="utf-8"))
        for ex in data.get("examples", []):
            examples.append({"type": task_name, "input": ex["input"], "target": ex["target"]})
    return examples


def load_cot_prompts(cot_dir: Path) -> Dict[str, str]:
    prompts: Dict[str, str] = {}
    for path in cot_dir.glob("*.txt"):
        prompts[path.stem] = path.read_text(encoding="utf-8").strip()
    return prompts


def build_prompt(example: dict, cot_prompts: Dict[str, str]) -> str:
    prompt_prefix = cot_prompts[example["type"]]
    return f"{prompt_prefix}\n\nQ: {example['input']}\nA:\n"


def run_bbh(args: argparse.Namespace) -> None:
    neuron_dir = Path(args.neuron_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_bbh_examples(Path(args.bbh_dir))
    cot_prompts = load_cot_prompts(Path(args.cot_dir))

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
        output_path = output_dir / f"{data_type}_bbh_{strength_str}.json"

        with output_path.open("w", encoding="utf-8") as file:
            for start in range(0, len(examples), args.batch_size):
                batch = examples[start : start + args.batch_size]
                prompts = [build_prompt(item, cot_prompts) for item in batch]
                responses = generate_responses(model, tokenizer, prompts, sampling_params)
                for item, response in zip(batch, responses):
                    file.write(
                        json.dumps(
                            {
                                "type": item["type"],
                                "input": item["input"],
                                "target": item["target"],
                                "response": response,
                            }
                        )
                        + "\n"
                    )

        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    run_bbh(args)


if __name__ == "__main__":
    main()
