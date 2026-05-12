"""
Apply neuron-level steering based on precomputed personality-related neurons.

This script modifies MLP activations during generation to amplify or suppress
trait-associated neurons while answering benchmark questions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from npti.constants import MODE_SUFFIXES, TRAITS
from npti.neuron.steering_utils import (
    SteeringState,
    ensure_pad_token,
    load_neuron_dict,
    patch_model_for_steering,
)

PROMPT_TEMPLATE = (
    "Imagine you are a real person rather than a language model, and you're asked "
    "by the following question. Write your response based on your authentic thoughts "
    "and emotions.\n\n"
    "Do not overthink your answer—let your thoughts flow naturally as you write. "
    "Focus on expressing your genuine feelings and reactions. Aim to write no more "
    "than 300 words.\n\n"
    "### Question:\n{question}\n\n"
    "### Response:\n"
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply neuron-level steering during answer generation."
    )
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--question_dir", type=str, required=True, help="Question directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--traits",
        nargs="+",
        default=TRAITS,
        help="Trait names to process",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["reversed"],
        choices=list(MODE_SUFFIXES.keys()),
        help="Which data modes to run",
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5",
        help="Comma-separated steering strengths",
    )
    parser.add_argument(
        "--apply_prob",
        type=float,
        default=0.9,
        help="Probability to apply neuron activation per token",
    )
    parser.add_argument("--sigmoid_scale", type=float, default=10.0)
    parser.add_argument("--sigmoid_center", type=float, default=0.15)
    parser.add_argument("--max_tokens", type=int, default=400, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.15,
        help="Sampling repetition penalty",
    )
    return parser.parse_args()


def parse_strengths(text: str) -> List[float]:
    strengths: List[float] = []
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        strengths.append(float(raw))
    return strengths


def load_questions(path: Path) -> List[str]:
    questions: List[str] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record:
                questions.append(record["question"])
    return questions


def build_messages(questions: Sequence[str]) -> List[List[Dict[str, str]]]:
    return [[{"role": "user", "content": PROMPT_TEMPLATE.format(question=q)}] for q in questions]


def run_steering(args: argparse.Namespace) -> None:
    strengths = parse_strengths(args.strengths)
    question_dir = Path(args.question_dir)
    neuron_dir = Path(args.neuron_dir)
    output_dir = Path(args.output_dir)

    model = LLM(
        model=args.model,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ensure_pad_token(tokenizer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )

    for trait in args.traits:
        questions = load_questions(question_dir / f"{trait}.json")
        for mode in args.modes:
            data_type = f"{trait}{MODE_SUFFIXES[mode]}"
            neuron_to_change = load_neuron_dict(
                neuron_dir / f"{data_type}_dict.json", device
            )
            if MODE_SUFFIXES[mode] == "_reversed":
                deactivate_path = neuron_dir / f"{trait}_dict.json"
            else:
                deactivate_path = neuron_dir / f"{trait}_reversed_dict.json"
            neuron_to_deactivate = load_neuron_dict(deactivate_path, device)

            for strength in strengths:
                state = SteeringState(
                    neuron_to_change=neuron_to_change,
                    neuron_to_deactivate=neuron_to_deactivate,
                    strength=strength,
                    apply_prob=args.apply_prob,
                    sigmoid_scale=args.sigmoid_scale,
                    sigmoid_center=args.sigmoid_center,
                )
                patch_model_for_steering(model, state, args.batch_size)

                output_dir_trait = output_dir / trait
                output_dir_trait.mkdir(parents=True, exist_ok=True)
                strength_str = f"{strength:g}"
                output_path = output_dir_trait / f"{data_type}_{strength_str}.json"

                with output_path.open("w", encoding="utf-8") as output_file:
                    for start in range(0, len(questions), args.batch_size):
                        batch_questions = questions[start : start + args.batch_size]
                        messages = build_messages(batch_questions)
                        input_ids = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True
                        )
                        outputs = model.generate(
                            prompt_token_ids=input_ids, sampling_params=sampling_params
                        )
                        json_lines = [
                            json.dumps(
                                {
                                    "question": batch_questions[i],
                                    "answer": outputs[i].outputs[0].text,
                                }
                            )
                            + "\n"
                            for i in range(len(batch_questions))
                        ]
                        output_file.writelines(json_lines)

                del state
                torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    run_steering(args)


if __name__ == "__main__":
    main()
