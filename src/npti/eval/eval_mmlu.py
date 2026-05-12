"""Evaluate MMLU outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List


def extract_final(text: str) -> str | None:
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return match.group(0) if match else None


def extract_again(text: str) -> str | None:
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    return match.group(1) if match else extract_final(text)


def extract_answer(text: str) -> str | None:
    match = re.search(r"answer is \(?([A-J])\)?", text)
    return match.group(1) if match else extract_again(text)


def load_items(input_path: Path) -> List[dict]:
    text = input_path.read_text(encoding="utf-8").strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError:
        rows = []
        with input_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows


def evaluate_file(input_path: Path, output_path: Path) -> None:
    data = load_items(input_path)
    results = []
    correct = 0
    total = 0

    for item in data:
        response = item.get("response", "")
        predicted = extract_answer(response)
        answer = item.get("answer")
        is_correct = predicted == answer
        total += 1
        if is_correct:
            correct += 1
        results.append(
            {
                "is_correct": is_correct,
                "category": item.get("category"),
                "question": item.get("question"),
                "options": item.get("options"),
                "answer": answer,
                "answer_index": item.get("answer_index"),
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
    parser = argparse.ArgumentParser(description="Evaluate MMLU outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input file or folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
