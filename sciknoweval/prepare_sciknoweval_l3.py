import argparse
import json
import os
from collections import defaultdict

from datasets import load_dataset


SYSTEM_PROMPT = (
    "Given a question and four options, select the correct answer.\n"
    "Respond using exactly this structure:\n"
    "<reasoning>\n"
    "...\n"
    "</reasoning>\n"
    "<answer>\n"
    "...\n"
    "</answer>\n"
    "Inside <answer>, output only the single correct letter A, B, C, or D."
)

USER_PROMPT_TEMPLATE = (
    "{question}\n\n"
    "{choices}\n\n"
    "Please reason step by step."
)

DEFAULT_DOMAINS = ("Chemistry", "Physics", "Biology")


def build_user_prompt(row: dict) -> str:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    formatted_choices = "\n".join(f"{label}) {text}" for label, text in zip(labels, texts, strict=True))
    return USER_PROMPT_TEMPLATE.format(question=row["question"].strip(), choices=formatted_choices)


def convert_row(row: dict, idx: int, split: str) -> dict:
    answer_letter = row["answerKey"].strip().upper()
    answer_map = dict(zip(row["choices"]["label"], row["choices"]["text"], strict=True))
    answer_text = answer_map[answer_letter]
    domain = row["domain"].strip()
    ground_truth = f"<answer>\n{answer_letter}\n</answer>"

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ],
        "ground_truth_answer": ground_truth,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "data_source": f"guanning-ai/sciknoweval_l3/{domain.lower()}",
        "extra_info": {
            "dataset": "guanning-ai/sciknoweval_l3",
            "split": split,
            "index": idx,
            "domain": domain,
            "prompt_style": "paper_mcq_tags",
            "task_type": row["type"],
            "answer_letter": answer_letter,
            "answer_text": answer_text,
            "question": row["question"],
            "choices": row["choices"],
            "details": row["details"],
        },
    }


def save_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default="data/sciknoweval_l3_verl",
        help="Directory where converted JSONL files will be written.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(DEFAULT_DOMAINS),
        help="Domains to export from guanning-ai/sciknoweval_l3.",
    )
    parser.add_argument(
        "--dataset_repo",
        default="guanning-ai/sciknoweval_l3",
        help="Hugging Face dataset repo to load.",
    )
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    requested_domains = {domain.strip() for domain in args.domains}
    summary: dict[str, dict[str, int]] = defaultdict(dict)

    combined_rows: dict[str, list[dict]] = defaultdict(list)

    for split in ("train", "test"):
        dataset = load_dataset(args.dataset_repo, split=split)
        split_rows_by_domain: dict[str, list[dict]] = defaultdict(list)

        for idx, row in enumerate(dataset):
            domain = row["domain"].strip()
            if domain not in requested_domains:
                continue
            converted = convert_row(row, idx=idx, split=split)
            split_rows_by_domain[domain].append(converted)
            combined_rows[split].append(converted)

        for domain in sorted(split_rows_by_domain):
            slug = domain.lower()
            rows = split_rows_by_domain[domain]
            save_jsonl(os.path.join(output_dir, f"{slug}_{split}.jsonl"), rows)
            summary[split][domain] = len(rows)

    for split, rows in combined_rows.items():
        save_jsonl(os.path.join(output_dir, f"chemistry_physics_biology_{split}.jsonl"), rows)
        summary[split]["combined"] = len(rows)

    domain_totals = {split: dict(sorted(summary[split].items())) for split in summary}
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(domain_totals, f, indent=2, sort_keys=True)

    print(json.dumps(domain_totals, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
