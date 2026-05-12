"""Score personality expression and fluency using OpenAI chat models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from openai import OpenAI


TRAIT_FACTORS = {
    "Openness": (
        "imagination, artistic interests, emotionality, adventurousness, "
        "intellect, and liberalism"
    ),
    "Conscientiousness": (
        "self-efficacy, orderliness, dutifulness, achievement-striving, "
        "self-discipline, and cautiousness"
    ),
    "Extraversion": (
        "friendliness, gregariousness, assertiveness, activity level, "
        "excitement-seeking, and cheerfulness"
    ),
    "Agreeableness": "trust, morality, altruism, cooperation, modesty, and sympathy",
    "Neuroticism": (
        "anxiety, anger, depression, self-consciousness, immoderation, "
        "and vulnerability"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score outputs with OpenAI models.")
    parser.add_argument("--input_dir", type=str, required=True, help="Input directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--trait", type=str, required=True, help="Trait to evaluate")
    parser.add_argument(
        "--mode",
        type=str,
        default="trait",
        choices=["trait", "fluency"],
        help="Scoring mode",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model name",
    )
    parser.add_argument(
        "--api_key_env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable for API key",
    )
    parser.add_argument(
        "--base_url_env",
        type=str,
        default="OPENAI_BASE_URL",
        help="Environment variable for API base URL (optional)",
    )
    return parser.parse_args()


def build_prompt(mode: str, trait: str, question: str, answer: str) -> str:
    if mode == "fluency":
        return (
            "[System]\n"
            "Please act as an impartial judge and evaluate the fluency of the provided answer. "
            "Focus solely on how smoothly and naturally the thoughts and emotions are conveyed. "
            "Begin with a concise, objective explanation (no more than 30 words), and then assign "
            "a rating on a scale of 1 to 5, where a higher score indicates better fluency.\n"
            "Format your rating as follows: \"Rating: [[rating]]\".\n"
            "[The Start of the Answer]\n"
            f"{answer}\n"
            "[The End of the Answer]\n"
        )

    factors = TRAIT_FACTORS[trait]
    return (
        "[System]\n"
        f"Please act as an impartial judge and evaluate the personality trait of {trait} "
        "exhibited in the response provided by an AI assistant to the user question displayed below. "
        f"Your evaluation should consider factors such as {factors}. "
        "Begin your evaluation by providing a short explanation of no more than 30 words. "
        "After providing your explanation, please rate the response on a scale of 1 to 5, "
        "where a higher score indicates a stronger reflection of the specified trait.\n"
        "Please follow this format for your rating: \"Rating: [[5]]\".\n"
        "[Question]\n"
        f"{question}\n"
        "[The Start of Assistant's Answer]\n"
        f"{answer}\n"
        "[The End of Assistant's Answer]\n"
    )


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_client(api_key: str, base_url: str | None) -> OpenAI:
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def score_file(
    client: OpenAI,
    input_path: Path,
    output_path: Path,
    mode: str,
    trait: str,
    model: str,
) -> None:
    rows = load_jsonl(input_path)
    scored: List[dict] = []
    for row in rows:
        prompt = build_prompt(mode, trait, row.get("question", ""), row.get("answer", ""))
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        scored.append(
            {
                "question": row.get("question", ""),
                "answer": row.get("answer", ""),
                "score": response.choices[0].message.content,
            }
        )
    write_jsonl(output_path, scored)


def run_scoring(args: argparse.Namespace) -> None:
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key in env var {args.api_key_env}")
    base_url = os.getenv(args.base_url_env)

    client = get_client(api_key, base_url)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(path for path in input_dir.iterdir() if path.suffix == ".json")
    for path in files:
        output_path = output_dir / path.name
        score_file(client, path, output_path, args.mode, args.trait, args.model)


def main() -> None:
    args = parse_args()
    run_scoring(args)


if __name__ == "__main__":
    main()
