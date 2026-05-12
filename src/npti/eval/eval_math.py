"""Evaluate MATH dataset outputs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List

import sympy
from sympy.parsing.latex import parse_latex

INVALID_ANSWER = "[invalidanswer]"
SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\\mathrm{th}",
    r"^\\circ",
    r"^{\\circ}",
    r"\\;",
    r",\\!",
    "{,}",
    '"',
    "\\dots",
]


def remove_boxed(text: str) -> str:
    try:
        if "\\boxed " in text:
            left = "\\boxed "
            if text[: len(left)] != left:
                return INVALID_ANSWER
            return text[len(left) :]

        left = "\\boxed{"
        if text[: len(left)] != left or text[-1] != "}":
            return INVALID_ANSWER
        return text[len(left) : -1]
    except Exception:
        return INVALID_ANSWER


def last_boxed_only_string(text: str) -> str:
    idx = text.rfind("\\boxed")
    if "\\boxed " in text:
        return "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = text.rfind("\\fbox")
        if idx < 0:
            return INVALID_ANSWER
    return INVALID_ANSWER


def normalize_final_answer(final_answer: str) -> str:
    final_answer = final_answer.split("=")[-1]
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer


def get_unnormalized_answer(text: str) -> str:
    end_seq = "I hope it is correct."
    text = text + end_seq
    match = re.search(
        r"Final Answer: The final answer is(.*?). I hope it is correct.",
        text,
    )
    if match:
        return match.group(1).strip()
    return INVALID_ANSWER


def is_equiv(x1: str, x2: str) -> bool:
    eval_logger = logging.getLogger(__name__)
    try:
        parsed_x1 = parse_latex(x1)
        parsed_x2 = parse_latex(x2)
    except Exception as exc:
        eval_logger.debug("Parse failure: %s", exc)
        return False

    try:
        diff = parsed_x1 - parsed_x2
    except Exception as exc:
        eval_logger.debug("Subtract failure: %s", exc)
        return False

    try:
        return sympy.simplify(diff) == 0
    except Exception as exc:
        eval_logger.debug("Simplify failure: %s", exc)
        return False


def evaluate_data(examples: List[Dict]) -> Dict:
    results = []
    correct_count = 0

    for item in examples:
        solution = item["solution"]
        response = item["response"]

        gold_raw = remove_boxed(last_boxed_only_string(solution))
        gold_norm = normalize_final_answer(gold_raw)

        pred_raw = get_unnormalized_answer(response)
        pred_norm = normalize_final_answer(pred_raw) if pred_raw != INVALID_ANSWER else INVALID_ANSWER

        is_correct = (
            pred_norm != INVALID_ANSWER
            and gold_norm != INVALID_ANSWER
            and (pred_norm.strip() == gold_norm.strip() or is_equiv(pred_norm, gold_norm))
        )
        correct_count += int(is_correct)

        results.append(
            {
                "is_correct": int(is_correct),
                "type": item.get("type"),
                "prompt": item.get("prompt"),
                "solution": solution,
                "response": response,
            }
        )

    accuracy = correct_count / len(examples) if examples else 0.0
    return {"accuracy": accuracy, "results": results}


def load_jsonl(path: Path) -> List[Dict]:
    data = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def evaluate_file(input_path: Path, output_path: Path) -> None:
    data = load_jsonl(input_path)
    eval_out = evaluate_data(data)
    accuracy = eval_out["accuracy"]

    output_path.write_text(
        json.dumps([accuracy, eval_out["results"]], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done. Acc = {accuracy:.4f}")
    print(f"Saved to: {output_path}")


def evaluate_folder(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in os.listdir(input_dir):
        if not (filename.lower().endswith(".jsonl") or filename.lower().endswith(".json")):
            continue
        in_path = input_dir / filename
        out_path = output_dir / f"{Path(filename).stem}_eval.json"
        evaluate_file(in_path, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MATH outputs.")
    parser.add_argument("--input", type=str, required=True, help="Input folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_folder(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
