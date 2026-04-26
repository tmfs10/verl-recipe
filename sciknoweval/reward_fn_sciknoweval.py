import re


ANSWER_RE = re.compile(r"(?i)answer\s*:\s*([ABCD])\b")
BOXED_RE = re.compile(r"\\boxed\{\s*([ABCD])\s*\}")
TAG_RE = re.compile(r"(?is)<answer>\s*([ABCD])\s*</answer>")
STANDALONE_RE = re.compile(r"(?im)^\s*([ABCD])(?:[\).\s]|$)")


def _extract_letter(text: str | None) -> str | None:
    if not text:
        return None

    candidates = TAG_RE.findall(text)
    if candidates:
        return candidates[-1].upper()

    candidates = ANSWER_RE.findall(text)
    if candidates:
        return candidates[-1].upper()

    candidates = BOXED_RE.findall(text)
    if candidates:
        return candidates[-1].upper()

    tail = text[-200:]
    candidates = STANDALONE_RE.findall(tail)
    if candidates:
        return candidates[-1].upper()

    return None


def _score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    pred = _extract_letter(solution_str)
    gold = _extract_letter(ground_truth)
    acc = pred is not None and gold is not None and pred == gold
    return {
        "score": 1.0 if acc else 0.0,
        "acc": acc,
        "pred": pred or "[INVALID]",
        "gold": gold or "[INVALID]",
        "data_source": data_source,
    }


def compute_score(
    data_source=None,
    solution_str=None,
    ground_truth=None,
    extra_info=None,
    data_sources=None,
    solution_strs=None,
    ground_truths=None,
    extra_infos=None,
    **kwargs,
):
    if data_sources is not None:
        extra_infos = extra_infos or [None] * len(data_sources)
        return [
            _score_single(ds, sol, gt, info, **kwargs)
            for ds, sol, gt, info in zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True)
        ]

    return _score_single(data_source, solution_str, ground_truth, extra_info, **kwargs)
