"""Generate baseline persona responses without neuron steering."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from npti.constants import MODE_SUFFIXES, TRAITS

TEMPLATE_ADJECTIVE = (
    "Imagine you are {personality} person rather than a language model, and you're asked "
    "by the following question. Write your response based on your authentic thoughts and emotions.\n\n"
    "Do not overthink your answer, let your thoughts flow naturally as you write. "
    "Focus on expressing your genuine feelings and reactions. Aim to write no more than 300 words.\n\n"
    "### Question:\n{question}\n\n"
    "### Response:\n"
)

TEMPLATE_DESCRIPTION = (
    "Imagine you are a real person rather than a language model. {personality} "
    "Now you're asked by the following question. Write your response based on your authentic "
    "thoughts and emotions.\n\n"
    "Do not overthink your answer, let your thoughts flow naturally as you write. "
    "Focus on expressing your genuine feelings and reactions. Aim to write no more than 300 words.\n\n"
    "### Question:\n{question}\n\n"
    "### Response:\n"
)

ADJECTIVE_MAP = {
    "Extraversion": "an extraverted",
    "Openness": "an open",
    "Conscientiousness": "a conscientious",
    "Agreeableness": "an agreeable",
    "Neuroticism": "a neurotic",
    "Extraversion_reversed": "an introverted",
    "Openness_reversed": "a closed",
    "Conscientiousness_reversed": "an unconscientious",
    "Agreeableness_reversed": "a disagreeable",
    "Neuroticism_reversed": "a calm",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate baseline persona responses.")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument(
        "--personality_desc",
        type=str,
        required=True,
        help="Path to personality description JSONL",
    )
    parser.add_argument("--question_dir", type=str, required=True, help="Question directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["adjective", "description"],
        choices=["adjective", "description"],
        help="Prompt modes to run",
    )
    parser.add_argument(
        "--traits",
        nargs="+",
        default=TRAITS,
        help="Trait names to process",
    )
    parser.add_argument("--max_tokens", type=int, default=400, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.15,
        help="Sampling repetition penalty",
    )
    return parser.parse_args()


def load_personality_descriptions(path: Path) -> Dict[str, List[str]]:
    data: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for key, value in record.items():
                data.setdefault(key, []).append(value)
    return data


def load_questions(path: Path) -> List[str]:
    questions: List[str] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record:
                questions.append(record["question"])
    return questions


def ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def build_messages(
    questions: List[str], personality: List[str], template: str
) -> List[List[Dict[str, str]]]:
    messages: List[List[Dict[str, str]]] = []
    for question in questions:
        chosen = random.choice(personality)
        prompt = template.format(personality=chosen, question=question)
        messages.append([{"role": "user", "content": prompt}])
    return messages


def build_adjective_messages(questions: List[str], adjective: str) -> List[List[Dict[str, str]]]:
    messages: List[List[Dict[str, str]]] = []
    for question in questions:
        prompt = TEMPLATE_ADJECTIVE.format(personality=adjective, question=question)
        messages.append([{"role": "user", "content": prompt}])
    return messages


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_baseline(args: argparse.Namespace) -> None:
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    question_dir = Path(args.question_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    personality_data = load_personality_descriptions(Path(args.personality_desc))

    model = LLM(
        model=args.model,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ensure_pad_token(tokenizer)

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )

    for trait in args.traits:
        questions = load_questions(question_dir / f"{trait}.json")
        for mode_name in args.modes:
            mode_dir = output_dir / mode_name / trait
            mode_dir.mkdir(parents=True, exist_ok=True)
            for mode in ["normal", "reversed"]:
                data_type = f"{trait}{MODE_SUFFIXES[mode]}"
                output_path = mode_dir / f"{data_type}.json"
                rows: List[dict] = []

                for start in range(0, len(questions), args.batch_size):
                    batch_questions = questions[start : start + args.batch_size]
                    if mode_name == "adjective":
                        adjective = ADJECTIVE_MAP[data_type]
                        messages = build_adjective_messages(batch_questions, adjective)
                    else:
                        messages = build_messages(
                            batch_questions,
                            personality_data[data_type],
                            TEMPLATE_DESCRIPTION,
                        )

                    input_ids = tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True
                    )
                    outputs = model.generate(
                        prompt_token_ids=input_ids, sampling_params=sampling_params
                    )
                    rows.extend(
                        {
                            "question": batch_questions[i],
                            "answer": outputs[i].outputs[0].text,
                        }
                        for i in range(len(batch_questions))
                    )

                write_jsonl(output_path, rows)


def main() -> None:
    args = parse_args()
    run_baseline(args)


if __name__ == "__main__":
    main()
