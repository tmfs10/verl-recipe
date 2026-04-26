SciKnowEval L3 prep for VERL

Source
- Paper: `Reinforcement Learning via Self-Distillation` (`arXiv:2601.20802`)
- Task source in the paper: L3 reasoning subsets from `SciKnowEval`
- HF dataset used here: `guanning-ai/sciknoweval_l3`

Included domains
- `Chemistry`
- `Physics`
- `Biology`

Files written by the prep script
- `chemistry_train.jsonl`
- `chemistry_test.jsonl`
- `physics_train.jsonl`
- `physics_test.jsonl`
- `biology_train.jsonl`
- `biology_test.jsonl`
- `chemistry_physics_biology_train.jsonl`
- `chemistry_physics_biology_test.jsonl`

Format
- Each row contains:
  - `messages`
  - `ground_truth_answer`
  - `data_source`
  - `extra_info`

Prompt format
- The exported prompts follow the paper's multiple-choice structure:
  - a `system` message that requires `<reasoning>` and `<answer>` tags
  - a `user` message containing the question, the 4 options, and `Please reason step by step.`
- `ground_truth_answer` is stored as:
  - `<answer>\nLETTER\n</answer>`

Run
```bash
python recipe/sciknoweval/prepare_sciknoweval_l3.py --output_dir data/sciknoweval_l3_verl
```

Reward function
- Use [`reward_fn_sciknoweval.py`](/home/siddjain/workspace/verl/verl_main/recipe/sciknoweval/reward_fn_sciknoweval.py) as the custom reward function for GRPO.
- It prefers the paper-style `<answer>LETTER</answer>` format and also accepts a few common fallbacks.

Notes
- The same JSONL files work for both GRPO and OPSD.
- For OPSD, the default `algorithm.opsd.ground_truth_field=ground_truth_answer` already matches this export.
