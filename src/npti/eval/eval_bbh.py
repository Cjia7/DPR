"""Evaluate BBH outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List


def normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    text = text.rstrip(".!?:;\uFF1A\uFF1B").strip()
    return text.lower()


def extract_predicted_answer(response: str | None) -> str | None:
    if response is None:
        return None
    text = str(response)
    lower = text.lower()
    marker = "so the answer is"

    idx = lower.rfind(marker)
    if idx == -1:
        last_line = text.strip().splitlines()[-1] if text.strip() else ""
        answer = last_line
    else:
        answer = text[idx + len(marker) :]

    answer = answer.strip().strip("'\"").strip()
    answer = answer.rstrip(".!?:;\uFF1A\uFF1B").strip()
    return answer if answer else None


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
        response = item.get("response")
        predicted = extract_predicted_answer(response)
        target = item.get("target")

        is_correct = normalize_answer(predicted) == normalize_answer(target)
        total += 1
        if is_correct:
            correct += 1
        results.append(
            {
                "is_correct": is_correct,
                "type": item.get("type"),
                "input": item.get("input"),
                "target": target,
                "predicted": predicted,
                "response": response,
            }
        )

    acc = correct / total if total else 0.0
    output_path.write_text(
        json.dumps(
            {
                "acc": acc,
                "total": total,
                "correct": correct,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"File: {input_path.name} | Acc = {acc:.4f}, total = {total}, correct = {correct}")


def evaluate_folder(input_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if input_path.is_file():
        if input_path.suffix.lower() not in {".json", ".jsonl"}:
            raise ValueError(f"Unsupported file type: {input_path}")
        out_path = output_dir / f"{input_path.stem}_eval.json"
        evaluate_file(input_path, out_path)
        return

    for path in input_path.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        out_path = output_dir / f"{path.stem}_eval.json"
        evaluate_file(path, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BBH outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input file or folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
