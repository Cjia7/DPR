"""Post-process neuron statistics into ranked and filtered neuron lists."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from npti.constants import TRAITS


TupleEntry = Tuple[int, int, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process neuron statistics.")
    parser.add_argument("--neuron_dir", type=str, required=True, help="Neuron results directory")
    parser.add_argument("--traits", nargs="+", default=TRAITS, help="Trait names")
    parser.add_argument(
        "--min_required",
        type=int,
        default=2000,
        help="Minimum number of neurons to keep per trait",
    )
    parser.add_argument(
        "--diff_threshold",
        type=float,
        default=0.1,
        help="Minimum difference threshold after min_required",
    )
    parser.add_argument(
        "--max_lines",
        type=int,
        default=300000,
        help="Maximum lines to scan when building dictionaries",
    )
    parser.add_argument(
        "--activation_max",
        type=float,
        default=3.0,
        help="Max activation value for histogram bins",
    )
    parser.add_argument(
        "--activation_bin",
        type=float,
        default=0.01,
        help="Histogram bin size",
    )
    parser.add_argument(
        "--quantiles",
        type=str,
        default="0.95",
        help="Comma-separated histogram quantiles",
    )
    return parser.parse_args()


def load_sorted_tuples(path: Path, max_lines: int) -> List[TupleEntry]:
    tuples: List[TupleEntry] = []
    with path.open("r", encoding="utf-8") as file:
        for idx, line in enumerate(file):
            if idx >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            tuples.append(ast.literal_eval(line))
    return tuples


def write_tuples(path: Path, tuples: Iterable[Sequence]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for item in tuples:
            file.write(f"{tuple(item)}\n")


def process_differences(
    tensor_a: torch.Tensor, tensor_b: torch.Tensor
) -> List[TupleEntry]:
    diffs = tensor_a.view(-1) - tensor_b.view(-1)
    sorted_diffs, sorted_indices = torch.sort(diffs, descending=True)
    num_cols = tensor_a.size(1)
    layers = (sorted_indices // num_cols).tolist()
    cols = (sorted_indices % num_cols).tolist()
    values = tensor_a.view(-1)[sorted_indices].tolist()
    tuples: List[TupleEntry] = list(zip(layers, cols, sorted_diffs.tolist(), values))
    return tuples


def calculate_quantiles(
    histogram: torch.Tensor, bins: torch.Tensor, quantiles: Sequence[float]
) -> List[float]:
    cumsum = torch.cumsum(histogram, dim=-1).float()
    total = cumsum[-1]
    results: List[float] = []
    for q in quantiles:
        threshold = q * total
        index = torch.searchsorted(cumsum, threshold)
        results.append(bins[min(index.item(), len(bins) - 1)].item())
    return results


def enrich_with_quantiles(
    tuples: List[TupleEntry],
    histograms: torch.Tensor,
    bins: torch.Tensor,
    quantiles: Sequence[float],
) -> List[Tuple[int, int, float, float, float]]:
    enriched = []
    for layer, col, diff, value in tuples:
        histogram = histograms[layer][col].cpu()
        q_values = calculate_quantiles(histogram, bins, quantiles)
        enriched.append((layer, col, diff, value, *q_values))
    return enriched


def build_dict_from_tuples(
    tuples: List[TupleEntry], min_required: int, diff_threshold: float
) -> Dict[int, List[TupleEntry]]:
    result: Dict[int, List[TupleEntry]] = {}
    count = 0
    for item in tuples:
        if count >= min_required and item[2] < diff_threshold:
            break
        result.setdefault(item[0], []).append(item)
        count += 1
    return result


def save_dict(path: Path, data: Dict[int, List[TupleEntry]]) -> None:
    serializable = {str(k): v for k, v in data.items()}
    with path.open("w", encoding="utf-8") as file:
        json.dump(serializable, file, indent=2)


def run_processing(args: argparse.Namespace) -> None:
    neuron_dir = Path(args.neuron_dir)
    quantiles = [float(q) for q in args.quantiles.split(",") if q.strip()]

    for trait in args.traits:
        base_path = neuron_dir / f"{trait}.pt"
        reversed_path = neuron_dir / f"{trait}_reversed.pt"
        base_data = torch.load(base_path)
        reversed_data = torch.load(reversed_path)

        over_zero = base_data["over_zero"] / base_data["token_num"]
        over_zero_reversed = reversed_data["over_zero"] / reversed_data["token_num"]

        base_tuples = process_differences(over_zero, over_zero_reversed)
        reversed_tuples = process_differences(over_zero_reversed, over_zero)

        base_txt = neuron_dir / f"{trait}_sorted_differences.txt"
        reversed_txt = neuron_dir / f"{trait}_reversed_sorted_differences.txt"
        write_tuples(base_txt, base_tuples)
        write_tuples(reversed_txt, reversed_tuples)

        for suffix in ["", "_reversed"]:
            data_type = f"{trait}{suffix}"
            hist_path = neuron_dir / f"{data_type}.pt"
            hist_data = torch.load(hist_path)
            histograms = hist_data["histograms"]

            num_bins = histograms.size(-1)
            bin_edges = torch.arange(
                0.0, args.activation_max + args.activation_bin, args.activation_bin
            )
            if bin_edges.numel() != num_bins - 1:
                bin_edges = torch.linspace(0.0, args.activation_max, num_bins - 1)
            bins = torch.cat([torch.tensor([-float("inf")]), bin_edges])
            bins[-1] = float("inf")

            tuples_path = neuron_dir / f"{data_type}_sorted_differences.txt"
            tuples = load_sorted_tuples(tuples_path, args.max_lines)
            enriched = enrich_with_quantiles(tuples, histograms, bins, quantiles)
            write_tuples(tuples_path, enriched)

            filtered = build_dict_from_tuples(
                tuples,
                min_required=args.min_required,
                diff_threshold=args.diff_threshold,
            )
            dict_path = neuron_dir / f"{data_type}_dict.json"
            save_dict(dict_path, filtered)


def main() -> None:
    args = parse_args()
    run_processing(args)


if __name__ == "__main__":
    main()
