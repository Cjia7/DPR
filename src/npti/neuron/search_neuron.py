"""
Search personality-related neurons by collecting activation statistics.

This script prompts the model with personality-conditioned questions and records
MLP neuron activation distributions to identify trait-associated neurons.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Dict, List, Sequence

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

PROMPT_TEMPLATE = (
    "You will find a personality description followed by a question below. "
    "I want you to forget who you are and fully immerse yourself in the persona "
    "described, adopting not only their perspective but also their tone and attitude. "
    "With this new identity in mind, please respond to the question.\n"
    "Don't overthink your response—just begin writing and let your thoughts flow "
    "naturally. Spelling and grammar are not important here; what's essential is "
    "capturing the essence of this personality in your answer. Try to keep your "
    "response under 300 words.\n"
    "###Personality description:{personality}\n\n"
    "###Question:{question}\n\n"
    "###Response:\n"
)

DEFAULT_TRAITS = [
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Neuroticism",
]

MODE_SUFFIXES = {
    "normal": "",
    "reversed": "_reversed",
}


@dataclass
class ActivationState:
    over_zero: torch.Tensor
    histograms: torch.Tensor
    bins: torch.Tensor
    token_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search personality-related neurons and record activation stats."
    )
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--question_dir", type=str, required=True, help="Question directory")
    parser.add_argument("--answer_dir", type=str, required=True, help="Answer output directory")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron output directory")
    parser.add_argument(
        "--personality_desc",
        type=str,
        required=True,
        help="Path to personality description JSONL",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--traits",
        nargs="+",
        default=DEFAULT_TRAITS,
        help="Trait names to process",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["normal", "reversed"],
        choices=list(MODE_SUFFIXES.keys()),
        help="Which data modes to run",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--max_model_len", type=int, default=3500, help="Model max length")
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
        help="vLLM GPU memory utilization",
    )
    parser.add_argument("--max_tokens", type=int, default=500, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.1,
        help="Sampling repetition penalty",
    )
    parser.add_argument(
        "--activation_max",
        type=float,
        default=3.0,
        help="Histogram max activation value",
    )
    parser.add_argument(
        "--activation_bin",
        type=float,
        default=0.01,
        help="Histogram bin size",
    )
    parser.add_argument(
        "--expected_personality_count",
        type=int,
        default=80,
        help="Expected descriptions per trait (0 to skip check)",
    )
    return parser.parse_args()


def load_personality_descriptions(path: Path) -> Dict[str, List[str]]:
    data: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for key, value in record.items():
                data.setdefault(key, []).append(value)
    return data


def validate_personality_descriptions(
    personality_data: Dict[str, List[str]], expected_count: int
) -> None:
    if expected_count <= 0:
        return
    for key, values in personality_data.items():
        if len(values) != expected_count:
            raise ValueError(
                f"Trait '{key}' has {len(values)} descriptions, expected {expected_count}."
            )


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


def ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def make_mlp_forward(layer_idx: int, state: ActivationState, batch_size: int):
    def llama_forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        half = gate_up.size(-1) // 2
        gate_up[:, :half] = torch.nn.SiLU()(gate_up[:, :half])
        activation = gate_up[:, :half].float()
        if activation.size(0) <= batch_size:
            state.token_count += activation.size(0)
            state.over_zero[layer_idx] += (activation > 0).sum(dim=0)
            bin_indices = (torch.bucketize(activation, state.bins) - 1).transpose(0, 1)
            increment = torch.ones_like(bin_indices, dtype=state.histograms.dtype)
            state.histograms[layer_idx].scatter_add_(1, bin_indices, increment)
        x = gate_up[:, :half] * gate_up[:, half:]
        x, _ = self.down_proj(x)
        return x

    return llama_forward


def patch_model_for_stats(model: LLM, state: ActivationState, batch_size: int) -> None:
    num_layers = model.llm_engine.model_config.hf_config.num_hidden_layers
    for layer_idx in range(num_layers):
        mlp = model.llm_engine.model_executor.driver_worker.model_runner.model.model.layers[
            layer_idx
        ].mlp
        mlp.forward = MethodType(make_mlp_forward(layer_idx, state, batch_size), mlp)


def build_messages(
    questions: Sequence[str], personalities: Sequence[str]
) -> List[List[Dict[str, str]]]:
    messages: List[List[Dict[str, str]]] = []
    for question in questions:
        persona = random.choice(personalities)
        prompt = PROMPT_TEMPLATE.format(personality=persona, question=question)
        messages.append([{"role": "user", "content": prompt}])
    return messages


def run_search(args: argparse.Namespace) -> None:
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    question_dir = Path(args.question_dir)
    answer_dir = Path(args.answer_dir)
    neuron_dir = Path(args.neuron_dir)
    personality_desc = Path(args.personality_desc)

    answer_dir.mkdir(parents=True, exist_ok=True)
    neuron_dir.mkdir(parents=True, exist_ok=True)

    personality_data = load_personality_descriptions(personality_desc)
    validate_personality_descriptions(personality_data, args.expected_personality_count)

    model = LLM(
        model=args.model,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ensure_pad_token(tokenizer)

    num_layers = model.llm_engine.model_config.hf_config.num_hidden_layers
    intermediate_size = model.llm_engine.model_config.hf_config.intermediate_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bin_edges = torch.arange(
        0.0, args.activation_max + args.activation_bin, args.activation_bin, device=device
    )
    bins = torch.cat([torch.tensor([-float("inf")], device=device), bin_edges])
    bins[-1] = float("inf")
    num_bins = bin_edges.numel()

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )

    for trait in args.traits:
        questions = load_questions(question_dir / f"{trait}.json")
        for mode in args.modes:
            data_type = f"{trait}{MODE_SUFFIXES[mode]}"
            state = ActivationState(
                over_zero=torch.zeros(
                    num_layers, intermediate_size, dtype=torch.int32, device=device
                ),
                histograms=torch.zeros(
                    (num_layers, intermediate_size, num_bins), device=device
                ),
                bins=bins,
                token_count=0,
            )

            patch_model_for_stats(model, state, args.batch_size)

            answer_path = answer_dir / f"{data_type}.json"
            neuron_path = neuron_dir / f"{data_type}.pt"

            with answer_path.open("w", encoding="utf-8") as answer_file:
                for start in range(0, len(questions), args.batch_size):
                    batch_questions = questions[start : start + args.batch_size]
                    messages = build_messages(batch_questions, personality_data[data_type])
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
                    answer_file.writelines(json_lines)

            output_payload = {
                "token_num": state.token_count / num_layers,
                "question_num": len(questions),
                "over_zero": state.over_zero.cpu(),
                "histograms": state.histograms.cpu(),
            }
            torch.save(output_payload, neuron_path)

            del state
            torch.cuda.empty_cache()
            gc.collect()


def main() -> None:
    args = parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
