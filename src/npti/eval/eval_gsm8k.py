"""Evaluate GSM8K outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List

INVALID_ANSWER = "[invalid]"


def extract_number(text: str | None) -> float | None:
    if text is None:
        return None
    cleaned = text.replace(",", "")
    match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", cleaned)
    if match:
        return float(match.group(1))
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if matches:
        return float(matches[-1])
    return None


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def evaluate_file(input_path: Path, output_path: Path) -> None:
    data = load_jsonl(input_path)
    results = []
    correct = 0
    total = 0

    for item in data:
        response = item.get("response", "")
        gold = item.get("answer", "")
        pred_val = extract_number(response)
        gold_val = extract_number(gold)

        is_correct = False
        if pred_val is not None and gold_val is not None:
            is_correct = abs(pred_val - gold_val) < 1e-4

        total += 1
        if is_correct:
            correct += 1
        results.append(
            {
                "is_correct": is_correct,
                "question": item.get("prompt") or item.get("question"),
                "gold_answer": gold,
                "predicted": pred_val if pred_val is not None else INVALID_ANSWER,
                "response": response,
            }
        )

    acc = correct / total if total else 0.0
    output_path.write_text(
        json.dumps({"acc": acc, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"File: {input_path.name} | Acc = {acc:.4f}, total = {total}, correct = {correct}")


def evaluate_folder(input_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in input_path.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        out_path = output_dir / f"{path.stem}_eval.json"
        evaluate_file(path, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GSM8K outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
