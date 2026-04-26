import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset


def _build_prompt(example: dict, prompt_source: str) -> str:
    if prompt_source == "question":
        question = example.get("Question")
        if question is None or not str(question).strip():
            raise ValueError("Missing non-empty 'Question' field for prompt_source=question.")
        return str(question)

    if prompt_source == "problem":
        problem = example.get("problem")
        if problem is None or not str(problem).strip():
            raise ValueError("Missing non-empty 'problem' field for prompt_source=problem.")
        return f"Return your final response within \\boxed{{}}. {problem}"

    if prompt_source == "opsd_paper":
        problem = example.get("problem")
        if problem is None or not str(problem).strip():
            raise ValueError("Missing non-empty 'problem' field for prompt_source=opsd_paper.")
        return (
            f"Problem: {problem}\n\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        )

    raise ValueError(f"Unsupported prompt_source: {prompt_source}")


def _convert_row(example: dict) -> dict:
    prompt = _build_prompt(example, prompt_source=example["_prompt_source"])
    answer = str(example["Answer"]).strip()
    solution = str(example["solution"]).strip()
    original_problem = str(example["problem"]).strip()

    return {
        "data_source": "openthoughts_math_30k_opsd",
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        # OPSD uses this as the privileged teacher-side reference solution.
        "ground_truth_answer": solution,
        # Keep the short final answer separately for math reward / analysis.
        "final_answer": answer,
        "problem": original_problem,
        "reward_model": {
            "ground_truth": json.dumps(answer),
        },
        "extra_info": {
            "line_number": int(example["_orig_idx"]),
            "problemtype": json.dumps("math"),
            "source": json.dumps(example.get("source")),
            "generated_token_count": json.dumps(example.get("generated_token_count")),
            "correct": json.dumps(example.get("correct")),
            "prompt_source": json.dumps(example["_prompt_source"]),
        },
    }


def _write_jsonl(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local_dataset_path",
        required=True,
        help="Local path to the downloaded siyanzhao/Openthoughts_math_30k_opsd dataset.",
    )
    parser.add_argument(
        "--output_dir",
        default="~/data/math/Openthoughts_math_30k_opsd_verl",
        help="Directory where the converted JSONL files will be written.",
    )
    parser.add_argument(
        "--eval_frac",
        type=float,
        default=0.007,
        help="Fraction of rows to reserve for eval. Matches the original GRPO script by default.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prompt_source",
        choices=["question", "problem", "opsd_paper"],
        default="question",
        help=(
            "Use the dataset's already-formatted Question field, derive a short prompt from problem, "
            "or build the original OPSD paper-style student prompt from problem."
        ),
    )
    args = parser.parse_args()

    output_dir = Path(os.path.expanduser(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.local_dataset_path, split="train")
    original_rows = len(dataset)

    dataset = dataset.map(lambda _, idx: {"_orig_idx": idx}, with_indices=True)
    if "correct" in dataset.column_names:
        dataset = dataset.filter(lambda example: bool(example.get("correct", True)))

    dataset = dataset.filter(lambda example: example.get("Answer") is not None and str(example["Answer"]).strip() != "")
    filtered_rows = len(dataset)

    dataset = dataset.map(lambda example: {"_prompt_source": args.prompt_source})
    split_dataset = dataset.train_test_split(test_size=args.eval_frac, seed=args.seed)

    converted_all = [_convert_row(example) for example in dataset]
    converted_train = [_convert_row(example) for example in split_dataset["train"]]
    converted_eval = [_convert_row(example) for example in split_dataset["test"]]

    _write_jsonl(converted_all, output_dir / "all.jsonl")
    _write_jsonl(converted_train, output_dir / "train.jsonl")
    _write_jsonl(converted_eval, output_dir / "eval.jsonl")

    manifest = {
        "source_dataset": args.local_dataset_path,
        "output_dir": str(output_dir),
        "prompt_source": args.prompt_source,
        "seed": args.seed,
        "eval_frac": args.eval_frac,
        "original_rows": original_rows,
        "rows_after_filtering": filtered_rows,
        "filtered_empty_answer_rows": original_rows - filtered_rows,
        "all_rows": len(converted_all),
        "train_rows": len(converted_train),
        "eval_rows": len(converted_eval),
        "notes": [
            "ground_truth_answer stores the full reference solution for OPSD teacher conditioning.",
            "reward_model.ground_truth stores the short final answer for math reward evaluation.",
            "Rows with empty Answer were dropped because they are unusable for verifier reward.",
        ],
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
