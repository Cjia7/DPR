"""Shared helpers for running benchmark generation with neuron steering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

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


@dataclass
class SteeringConfig:
    trait: str
    mode: str
    strength: float


def init_model(
    model_path: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool = True,
) -> tuple[LLM, AutoTokenizer]:
    model = LLM(
        model=model_path,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ensure_pad_token(tokenizer)
    return model, tokenizer


def build_state(
    neuron_dir: Path,
    trait: str,
    mode: str,
    strength: float,
    device: torch.device,
    apply_prob: float,
    sigmoid_scale: float,
    sigmoid_center: float,
) -> tuple[str, SteeringState]:
    data_type = f"{trait}{MODE_SUFFIXES[mode]}"
    change_path = neuron_dir / f"{data_type}_dict.json"
    if MODE_SUFFIXES[mode] == "_reversed":
        deactivate_path = neuron_dir / f"{trait}_dict.json"
    else:
        deactivate_path = neuron_dir / f"{trait}_reversed_dict.json"
    state = SteeringState(
        neuron_to_change=load_neuron_dict(change_path, device),
        neuron_to_deactivate=load_neuron_dict(deactivate_path, device),
        strength=strength,
        apply_prob=apply_prob,
        sigmoid_scale=sigmoid_scale,
        sigmoid_center=sigmoid_center,
    )
    return data_type, state


def iter_configs(
    traits: Sequence[str], modes: Sequence[str], strengths: Sequence[float]
) -> Iterable[SteeringConfig]:
    for trait in traits:
        for mode in modes:
            for strength in strengths:
                yield SteeringConfig(trait=trait, mode=mode, strength=strength)


def generate_responses(
    model: LLM,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    sampling_params: SamplingParams,
) -> List[str]:
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    outputs = model.generate(prompt_token_ids=input_ids, sampling_params=sampling_params)
    return [output.outputs[0].text for output in outputs]


def default_traits(traits: Sequence[str] | None = None) -> Sequence[str]:
    return traits if traits else TRAITS
