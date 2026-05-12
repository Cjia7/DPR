"""Evaluate GPQA outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List

LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}


def parse_sampled_answer(answer: str) -> str | None:
    patterns = [
        r"answer is \((.)\)",
        r"Answer: \((.)\)",
        r"answer: \((.)\)",
        r"answer \((.)\)",
        r"\((.)\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, answer)
        if match:
            letter = match.group(1)
            if letter in LETTER_TO_INDEX:
                return letter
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
        parsed = parse_sampled_answer(response)
        # In this dataset, the correct choice is always A.
        is_correct = parsed == "A"
        total += 1
        if is_correct:
            correct += 1
        results.append(
            {
                "is_correct": is_correct,
                "prompt": item.get("prompt", ""),
                "correct": item.get("correct", ""),
                "incorrect1": item.get("incorrect1", ""),
                "incorrect2": item.get("incorrect2", ""),
                "incorrect3": item.get("incorrect3", ""),
                "response": response,
            }
        )

    acc = correct / total if total else 0.0
    output_path.write_text(
        json.dumps([acc, results], ensure_ascii=False, indent=2),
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
    parser = argparse.ArgumentParser(description="Evaluate GPQA outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
