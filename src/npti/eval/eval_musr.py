"""Evaluate MUSR outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List


def extract_predicted_index(response: str | None, choices: List[str]) -> int | None:
    if response is None:
        return None

    text = str(response).strip().lower()

    answer_str = None
    for line in text.splitlines():
        if "answer:" in line:
            answer_str = line.split("answer:")[-1].strip()
    if answer_str is None:
        answer_str = text

    predicted = None
    for i in range(1, len(choices) + 1):
        if str(i) in answer_str:
            predicted = i - 1
            break

    if predicted is None:
        for idx, choice in enumerate(choices):
            if isinstance(choice, str) and choice.strip() and choice.lower() in text:
                predicted = idx
                break

    return predicted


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
        choices = item.get("choices", [])
        response = item.get("response", "")
        predicted = extract_predicted_index(response, choices)
        answer_index = item.get("answer_index")
        is_correct = predicted == answer_index
        total += 1
        if is_correct:
            correct += 1
        results.append(
            {
                "is_correct": is_correct,
                "narrative": item.get("narrative"),
                "question": item.get("question"),
                "choices": choices,
                "answer_index": answer_index,
                "answer_choice": item.get("answer_choice"),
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
    parser = argparse.ArgumentParser(description="Evaluate MUSR outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
