"""Utilities for applying neuron-level steering in vLLM models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Dict

import json
import torch
from vllm import LLM
from transformers import AutoTokenizer


@dataclass
class SteeringState:
    neuron_to_change: Dict[str, torch.Tensor]
    neuron_to_deactivate: Dict[str, torch.Tensor]
    strength: float
    apply_prob: float
    sigmoid_scale: float
    sigmoid_center: float


def load_neuron_dict(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    with path.open("r", encoding="utf-8") as file:
        raw = json.loads(file.read())
    parsed: Dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        parsed[key] = torch.tensor(value, device=device)
    return parsed


def ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def sigmoid(x: torch.Tensor, scale: float, center: float) -> torch.Tensor:
    return 1.0 / (1.0 + torch.exp(-scale * (x - center)))


def make_mlp_forward(layer_idx: int, state: SteeringState, batch_size: int):
    def llama_forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        half = gate_up.size(-1) // 2
        gate_up[:, :half] = torch.nn.SiLU()(gate_up[:, :half])

        if x.size(0) <= batch_size:
            key = str(layer_idx)
            change_tensor = state.neuron_to_change.get(key)
            if change_tensor is not None:
                indices = change_tensor[:, 1].long()
                values = change_tensor[:, 4]
                differences = change_tensor[:, 2]
                random_tensor = torch.rand(len(values), device=gate_up.device)
                apply_mask = random_tensor <= state.apply_prob
                if apply_mask.any():
                    scaled = values[apply_mask] * state.strength * sigmoid(
                        differences[apply_mask], state.sigmoid_scale, state.sigmoid_center
                    )
                    gate_up[:, indices[apply_mask]] += scaled

            deactivate_tensor = state.neuron_to_deactivate.get(key)
            if deactivate_tensor is not None:
                deactivate_indices = deactivate_tensor[:, 1].long()
                gate_up[:, deactivate_indices] = torch.min(
                    gate_up[:, deactivate_indices], torch.tensor(0.0, device=gate_up.device)
                )

        x = gate_up[:, :half] * gate_up[:, half:]
        x, _ = self.down_proj(x)
        return x

    return llama_forward


def patch_model_for_steering(model: LLM, state: SteeringState, batch_size: int) -> None:
    num_layers = model.llm_engine.model_config.hf_config.num_hidden_layers
    for layer_idx in range(num_layers):
        mlp = model.llm_engine.model_executor.driver_worker.model_runner.model.model.layers[
            layer_idx
        ].mlp
        mlp.forward = MethodType(make_mlp_forward(layer_idx, state, batch_size), mlp)
